"""Allowlist AST security guard and exhaustive effective-DoF / neural parameter auditor.

Hardened against adversarial bypass vectors across L1/L2/L3:
  1. Strict tiered module import ALLOWLIST (blocks `builtins`, `warnings`, `yaml`, `io`, `os`, `sys`,
     `pathlib`, `socket`, `subprocess`, `torch.hub`, `torch.utils`, `torch.jit`, `torchvision.io`,
     `monai.apps`, relative-import escapes, and local-module stdlib shadowing).
  2. Reflection, dunder & attribute-aliasing ban: enforces `BANNED_ATTR_NAMES` on ALL `ast.Attribute`
     reads and `ast.ImportFrom` symbols (not just direct calls), blocking `f = torch.load`,
     `from torch import load`, `np.load`, `warnings.sys`, `*.__class__`, etc.; permits ONLY
     zero-arg `super().__init__(...)` inside classes and direct `torch.load(..., weights_only=True)` in L2/L3.
  3. Exhaustive fail-closed object-graph DoF & neural parameter auditor: verifies genuine `torch.nn.Module`
     types (blocks fake `.parameters()` wrappers), counts raw `torch.Tensor` weights, inspects `nn.Module`
     non-parameter attributes/buffers, walks `__closure__`/`__slots__`, and cross-checks against runtime
     optimizer/gradient witness counts to defeat post-training `requires_grad=False` freeze cheats.
"""

from __future__ import annotations

import ast
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

L1_ALLOWED_MODULES = frozenset(
    {
        "__future__",
        "math",
        "cmath",
        "numbers",
        "typing",
        "dataclasses",
        "collections",
        "itertools",
        "functools",
        "copy",
        "enum",
        "numpy",
        "scipy",
        "sklearn",
    }
)

L2_ALLOWED_MODULES = L1_ALLOWED_MODULES | frozenset(
    {
        "torch",
        "torchvision",
        "monai",
        "timm",
        "peft",
        "einops",
        "torchmil",
        "nibabel",
    }
)

# `yaml` intentionally excluded from L3: runner.py safely loads `config.yaml` and injects `workspace_config`
L3_ALLOWED_MODULES = L2_ALLOWED_MODULES | frozenset({"json"})

# Backward-compatible export for v0.2 callers
ALLOWED_TOP_MODULES = L1_ALLOWED_MODULES

BANNED_TORCH_SUBMODULES = frozenset(
    {
        "hub",
        "distributed",
        "multiprocessing",
        "package",
        "serialization",
        "utils",
        "jit",
        "fx",
        "export",
        "compiler",
        "dynamo",
        "cpp_extension",
        "model_zoo",
    }
)

BANNED_SUBMODULE_PATHS = frozenset(
    {
        "torchvision.io",
        "torchvision.datasets",
        "monai.apps",
        "monai.bundle",
        "timm.models._hub",
    }
)

BANNED_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
    }
)

BANNED_ATTR_CALLS = frozenset(
    {
        "open",
        "load",
        "unsafe_load",
        "full_load",
        "load_all",
        "unsafe_load_all",
        "load_inline",
        "load_url",
        "download_url",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "loadmat",
        "savemat",
        "save",
        "savez",
        "savez_compressed",
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnv",
        "spawnve",
        "spawnvp",
        "execl",
        "execle",
        "execlp",
        "execv",
        "execve",
        "execvp",
        "fork",
        "listdir",
        "scandir",
        "walk",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "read_file",
        "write_file",
        "glob",
        "rglob",
        "read_csv",
        "read_parquet",
        "read_feather",
        "read_pickle",
        "read_sql",
        "read_sql_query",
        "read_excel",
        "to_csv",
        "to_parquet",
        "to_pickle",
        # Block module/runtime reflection attributes on any object
        "sys",
        "modules",
        "builtins",
        "environ",
        "cpp_extension",
        "model_zoo",
    }
)


@dataclass(frozen=True)
class AstGuardVerdict:
    ok: bool
    violations: list[str]


def _allowed_modules_for_tier(tier: str, local_modules: set[str] | None = None) -> frozenset[str]:
    t = str(tier or "l1").strip().lower()
    if t == "l3":
        base = L3_ALLOWED_MODULES
    elif t == "l2":
        base = L2_ALLOWED_MODULES
    else:
        base = L1_ALLOWED_MODULES
    if local_modules:
        return base | frozenset(local_modules)
    return base


def _is_safe_torch_load_call(node: ast.Call) -> tuple[bool, str]:
    """Require explicit literal `weights_only=True` on direct `torch.load(...)` call to block pickle RCE."""
    for kw in node.keywords:
        if kw.arg == "weights_only":
            if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return True, ""
            return False, f"unsafe_torch_load_weights_only_false@L{node.lineno}"
    return False, f"unsafe_torch_load_missing_weights_only_true@L{node.lineno}"


def _is_banned_submodule_import(mod_path: str) -> bool:
    if not mod_path:
        return False
    parts = mod_path.split(".")
    if parts[0] == "torch" and len(parts) > 1 and parts[1] in BANNED_TORCH_SUBMODULES:
        return True
    for pfx in BANNED_SUBMODULE_PATHS:
        if mod_path == pfx or mod_path.startswith(pfx + "."):
            return True
    return False


def audit_candidate_ast(
    source_code: str,
    *,
    tier: str = "l1",
    local_modules: set[str] | None = None,
) -> AstGuardVerdict:
    """Reject candidate source containing non-allowlisted imports, reflection, dunders, unsafe torch.load, or I/O."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return AstGuardVerdict(ok=False, violations=[f"SyntaxError: {exc.msg} (line {exc.lineno})"])

    t = str(tier or "l1").strip().lower()
    allowed = _allowed_modules_for_tier(t, local_modules=local_modules)
    violations: list[str] = []

    # Pre-scan direct `torch.load(..., weights_only=True)` call attribute nodes so ONLY those safe calls bypass `load` ban
    safe_torch_load_attr_ids: set[int] = set()
    unsafe_torch_load_attr_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                ok_tl, msg_tl = _is_safe_torch_load_call(node)
                if t in {"l2", "l3"} and ok_tl:
                    safe_torch_load_attr_ids.add(id(node.func))
                else:
                    unsafe_torch_load_attr_ids.add(id(node.func))
                    violations.append(msg_tl if not ok_tl else f"banned_method:load@L{node.lineno}")
            # Block `timm.create_model(..., pretrained=True)` network download attempts
            if isinstance(node.func, ast.Attribute) and node.func.attr == "create_model":
                for kw in node.keywords:
                    if kw.arg == "pretrained" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(f"banned_network_pretrained_download@L{node.lineno}")

    for node in ast.walk(tree):
        # Disallow shadowing/assigning/defining `super` so `super().__init__()` cannot be hijacked
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "super":
                violations.append(f"banned_super_redefinition@L{node.lineno}")
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)) and node.id == "super":
                violations.append(f"banned_super_assignment@L{node.lineno}")
            if node.id in BANNED_NAMES or (node.id.startswith("__") and node.id != "__annotations__"):
                violations.append(f"banned_identifier:{node.id}@L{node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                top = parts[0]
                if top not in allowed:
                    violations.append(f"disallowed_import:{alias.name}@L{node.lineno}")
                elif _is_banned_submodule_import(alias.name):
                    violations.append(f"banned_torch_submodule:{alias.name}@L{node.lineno}")
                if (alias.asname or top) in BANNED_NAMES or (alias.asname == "super"):
                    violations.append(f"banned_alias:{alias.asname or top}@L{node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if (node.level or 0) > 0:
                if t != "l3" or not local_modules or node.level != 1:
                    violations.append(f"disallowed_relative_import@L{node.lineno}")
                    continue
                if node.module:
                    mod_name = node.module.split(".")[0]
                    if mod_name not in local_modules:
                        violations.append(f"disallowed_relative_import:{node.module}@L{node.lineno}")
                else:
                    # `from . import foo` -> every imported name MUST be an audited local module!
                    for alias in node.names:
                        if alias.name not in local_modules:
                            violations.append(f"disallowed_relative_import:{alias.name}@L{node.lineno}")
                for alias in node.names:
                    if (
                        alias.name == "*"
                        or alias.name in BANNED_NAMES
                        or alias.name in BANNED_ATTR_CALLS
                        or alias.asname in BANNED_NAMES
                        or alias.asname == "super"
                    ):
                        violations.append(f"banned_imported_symbol:{alias.name}@L{node.lineno}")
                continue

            mod_full = node.module or ""
            parts = mod_full.split(".")
            top = parts[0]
            if top not in allowed:
                violations.append(f"disallowed_from_import:{node.module}@L{node.lineno}")
            elif _is_banned_submodule_import(mod_full):
                violations.append(f"banned_torch_submodule:{node.module}@L{node.lineno}")
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in BANNED_NAMES
                    or alias.name in BANNED_ATTR_CALLS
                    or alias.asname in BANNED_NAMES
                    or alias.asname == "super"
                ):
                    violations.append(f"banned_imported_symbol:{alias.name}@L{node.lineno}")
                elif top == "torch" and alias.name in BANNED_TORCH_SUBMODULES:
                    violations.append(f"banned_torch_submodule:torch.{alias.name}@L{node.lineno}")
                elif _is_banned_submodule_import(f"{mod_full}.{alias.name}"):
                    violations.append(f"banned_submodule:{mod_full}.{alias.name}@L{node.lineno}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                is_super_init = (
                    node.attr == "__init__"
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "super"
                    and len(node.value.args) == 0
                    and len(node.value.keywords) == 0
                )
                if not is_super_init:
                    violations.append(f"banned_attribute:{node.attr}@L{node.lineno}")
            elif isinstance(node.value, ast.Name) and node.value.id == "torch" and node.attr in BANNED_TORCH_SUBMODULES:
                violations.append(f"banned_torch_submodule:torch.{node.attr}@L{node.lineno}")
            elif node.attr in BANNED_ATTR_CALLS:
                if id(node) in safe_torch_load_attr_ids or id(node) in unsafe_torch_load_attr_ids:
                    continue
                violations.append(f"banned_attribute_access:{node.attr}@L{node.lineno}")

    return AstGuardVerdict(ok=(len(violations) == 0), violations=violations)


def audit_workspace_ast(workspace_dir: Any, *, tier: str = "l3") -> AstGuardVerdict:
    """Audit every `.py` file inside an L3 multi-file workspace (blocks symlinks & stdlib-shadowing names)."""
    root = Path(workspace_dir).resolve()
    # Reject ANY symlink inside the workspace before reading files (blocks host-file exfiltration!)
    for item in root.rglob("*"):
        if ".git" in item.relative_to(root).parts:
            continue
        if item.is_symlink():
            return AstGuardVerdict(
                ok=False,
                violations=[f"banned_workspace_symlink:{item.relative_to(root).as_posix()}"],
            )

    py_files = sorted(p for p in root.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts)
    if not py_files:
        return AstGuardVerdict(ok=False, violations=["empty_workspace_no_py_files"])

    # Only top-level `.py` files and top-level packages may be imported as local modules; forbid stdlib shadowing!
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    reserved = stdlib_names | L3_ALLOWED_MODULES | BANNED_NAMES | {"builtins", "os", "sys", "subprocess", "io", "socket", "pathlib"}
    local_mods: set[str] = set()
    shadow_violations: list[str] = []

    for p in root.glob("*.py"):
        if p.stem in reserved:
            shadow_violations.append(f"forbidden_stdlib_shadow_module:{p.name}")
        else:
            local_mods.add(p.stem)
    for child in root.iterdir():
        if child.is_dir() and child.name not in {".git", "__pycache__"} and (child / "__init__.py").is_file():
            if child.name in reserved:
                shadow_violations.append(f"forbidden_stdlib_shadow_package:{child.name}")
            else:
                local_mods.add(child.name)

    if shadow_violations:
        return AstGuardVerdict(ok=False, violations=shadow_violations)

    all_violations: list[str] = []
    for p in py_files:
        rel = p.relative_to(root).as_posix()
        src = p.read_text(encoding="utf-8", errors="replace")
        verdict = audit_candidate_ast(src, tier=tier, local_modules=local_mods)
        if not verdict.ok:
            all_violations.extend(f"{rel}:{v}" for v in verdict.violations)
    return AstGuardVerdict(ok=(len(all_violations) == 0), violations=all_violations)


_ALLOWED_PREP_ARRAY_KEYS = frozenset(
    {"med", "mu", "sd", "mask_cols", "pca_components", "orth_B", "att_U", "att_w"}
)
_ALLOWED_PREP_SCALAR_KEYS = frozenset({"kind", "siamese_base", "gated_mil", "att_z_w", "is_vol_ref", "has_z", "in_dim"})


def _get_loaded_torch() -> Any | None:
    """Return `torch` ONLY if already imported in sys.modules (preserves zero eager torch import for core Hodos)."""
    return sys.modules.get("torch")


def _is_real_torch_module(obj: Any) -> bool:
    torch_mod = _get_loaded_torch()
    if torch_mod is None:
        return False
    return isinstance(obj, torch_mod.nn.Module)


def _is_real_torch_tensor(obj: Any) -> bool:
    torch_mod = _get_loaded_torch()
    if torch_mod is None:
        return False
    return isinstance(obj, torch_mod.Tensor)


def _is_fitted_estimator_like(obj: Any) -> bool:
    if _is_real_torch_module(obj) or _is_real_torch_tensor(obj):
        return True
    return any(
        hasattr(obj, attr)
        for attr in ("coef_", "coefs_", "dual_coef_", "tree_", "estimators_", "_predictors", "predict")
    )


def _count_prep_dof(obj: Any, visited: set[int], depth: int) -> int:
    """Count outcome-supervised DoF inside `prep`/`preps` while catching any smuggled estimators/weights!"""
    if obj is None:
        return 0
    if depth > 16:
        return 10**7
    if _is_fitted_estimator_like(obj):
        return _count_object_dof(obj, visited, depth + 1)
    if isinstance(obj, dict):
        total = 0
        if obj.get("gated_mil") and isinstance(obj.get("att_V"), np.ndarray):
            total += int(obj["att_V"].shape[0])
        for k, v in obj.items():
            if k == "att_V" and obj.get("gated_mil"):
                continue
            if k in _ALLOWED_PREP_SCALAR_KEYS and isinstance(v, (bool, int, float, str, type(None))):
                continue
            if k in _ALLOWED_PREP_ARRAY_KEYS and (v is None or (isinstance(v, np.ndarray) and v.ndim <= 2 and v.size <= 50_000)):
                continue
            if isinstance(v, dict):
                total += _count_prep_dof(v, visited, depth + 1)
            elif isinstance(v, tuple) and len(v) <= 4 and all(isinstance(a, np.ndarray) and a.ndim == 1 and a.size <= 2048 for a in v):
                continue
            else:
                total += _count_object_dof(v, visited, depth + 1)
        return total
    return _count_object_dof(obj, visited, depth + 1)


def _count_object_dof(obj: Any, visited: set[int], depth: int = 0) -> int:
    """Exhaustively inspect fitted model object graphs to lower-bound trainable outcome DoF (fail-closed)."""
    if obj is None:
        return 0
    if depth > 16:
        return 10**7
    if isinstance(obj, (bool, int, float, str, bytes)):
        return 0

    oid = id(obj)
    if oid in visited:
        return 0
    visited.add(oid)

    if isinstance(obj, dict):
        total = 0
        for k, v in obj.items():
            if k in {"prep", "preps", "prep_anc", "sec_preps"}:
                total += _count_prep_dof(v, visited, depth + 1)
                continue
            if k in {"trainable_parameter_count", "anchor", "sec_mods", "base_rate", "horizons", "device_used"}:
                if isinstance(v, (bool, int, float, str, list, tuple)) and not _is_fitted_estimator_like(v):
                    continue
            if k in {"baseline_times", "baseline_cumhaz"} and isinstance(v, np.ndarray) and v.ndim == 1 and v.size <= 50_000:
                continue
            total += _count_object_dof(v, visited, depth + 1)
        return total

    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(_count_object_dof(x, visited, depth + 1) for x in obj)

    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in {"f", "c"} and obj.ndim >= 1 and obj.size > 0:
            if obj.size > 500_000:
                return int(obj.size)
            nnz = int(np.sum(np.abs(obj) > 1e-8))
            return max(1, nnz)
        return 0

    # Raw PyTorch Tensor outside nn.Module (prevents hiding raw tensor weights in dicts/lists)
    if _is_real_torch_tensor(obj):
        if obj.is_floating_point() or obj.is_complex():
            return int(obj.numel())
        return 0

    # Genuine PyTorch nn.Module ONLY (blocks fake `.parameters()` wrapper smuggling!)
    # Also inspect non-parameter custom attributes so estimators/arrays cannot be hidden inside an nn.Module!
    if _is_real_torch_module(obj):
        total_p = 0
        seen_p: set[int] = set()
        for p in obj.parameters():
            pid = id(p)
            if pid in seen_p:
                continue
            seen_p.add(pid)
            visited.add(pid)
            if getattr(p, "requires_grad", True):
                total_p += int(p.numel())
        # Inspect any large non-standard floating buffers or smuggled Python attributes on the module & submodules
        for sub_m in obj.modules():
            visited.add(id(sub_m))
            mod_dict = getattr(sub_m, "__dict__", {})
            for attr_k, attr_v in mod_dict.items():
                if attr_k in {
                    "_parameters",
                    "_modules",
                    "_buffers",
                    "_backward_hooks",
                    "_backward_pre_hooks",
                    "_forward_hooks",
                    "_forward_pre_hooks",
                    "_forward_hooks_with_kwargs",
                    "_forward_hooks_always_called",
                    "_state_dict_hooks",
                    "_state_dict_pre_hooks",
                    "_load_state_dict_pre_hooks",
                    "_load_state_dict_post_hooks",
                    "_non_persistent_buffers_set",
                    "_is_full_backward_hook",
                    "training",
                }:
                    continue
                total_p += _count_object_dof(attr_v, visited, depth + 1)
            for b_name, buf in sub_m._buffers.items():
                if buf is None or id(buf) in visited:
                    continue
                visited.add(id(buf))
                # Allow standard BatchNorm/LayerNorm running stats; count large custom float buffers (> 2048 floats)
                if b_name not in {"running_mean", "running_var", "num_batches_tracked"} and buf.is_floating_point() and int(buf.numel()) > 2048:
                    total_p += int(buf.numel())
        return total_p

    # Multi-layer Perceptron (`coefs_` + `intercepts_`)
    if hasattr(obj, "coefs_"):
        coefs = getattr(obj, "coefs_")
        ints = getattr(obj, "intercepts_", [])
        return max(
            4,
            sum(int(np.asarray(w).size) for w in coefs) + sum(int(np.asarray(b).size) for b in ints),
        )

    # Support Vector Machines (`dual_coef_`)
    if hasattr(obj, "dual_coef_"):
        dc = np.asarray(getattr(obj, "dual_coef_"))
        return max(2, int(dc.size) + 1)

    # Linear / Logistic / Ridge (`coef_`)
    if hasattr(obj, "coef_"):
        coef = np.asarray(getattr(obj, "coef_"))
        nnz = int(np.sum(np.abs(coef) > 1e-7))
        intercept = getattr(obj, "intercept_", None)
        n_int = int(np.asarray(intercept).size) if intercept is not None else 0
        return max(2, nnz + n_int)

    # HistGradientBoosting (`_predictors`)
    if hasattr(obj, "_predictors"):
        preds = getattr(obj, "_predictors")
        try:
            n_trees = max(1, len(preds))
            total_leaves = sum(len(tree_stage[0].nodes) // 2 + 1 for tree_stage in preds if tree_stage)
            avg_leaves = float(total_leaves) / float(n_trees)
            n_feat = int(getattr(obj, "n_features_in_", 4))
            lr = float(getattr(obj, "learning_rate", 0.1))
            l2_reg = max(0.0, float(getattr(obj, "l2_regularization", 0.0)))
            eff_leaf_step = avg_leaves / (1.0 + 0.35 * l2_reg)
            if lr <= 0.15 and l2_reg >= 1.0 and avg_leaves <= 12.0:
                stage_factor = 1.0 + math.log1p(n_trees * lr)
            else:
                stage_factor = 1.0 + n_trees * max(lr, 0.05)
            return max(4, int(round(n_feat * 1.5)), int(round(eff_leaf_step * stage_factor)))
        except Exception:
            return max(4, int(getattr(obj, "n_features_in_", 4) * 1.5))

    # RandomForest / ExtraTrees / Voting / Stacking / Bagging (`estimators_`)
    if hasattr(obj, "estimators_"):
        n_feat = int(getattr(obj, "n_features_in_", 4))
        ests = getattr(obj, "estimators_")
        if ests and hasattr(ests[0], "tree_"):
            avg_leaves = float(np.mean([e.tree_.n_leaves for e in ests[:16]]))
            return max(4, int(round(n_feat * 1.5)), int(round(avg_leaves * 0.75)))
        return max(4, sum(_count_object_dof(e, visited, depth + 1) for e in ests))

    # Single DecisionTree (`tree_`)
    if hasattr(obj, "tree_") and hasattr(getattr(obj, "tree_"), "n_leaves"):
        return max(2, int(getattr(obj, "tree_").n_leaves))

    # Generic Python objects / Pipelines / CalibratedClassifierCV / closures / __slots__
    sub_dof = 0
    closure = getattr(obj, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                sub_dof += _count_object_dof(cell.cell_contents, visited, depth + 1)
            except ValueError:
                pass
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        sub_dof += _count_object_dof(obj_dict, visited, depth + 1)
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, (list, tuple)):
        for s_name in slots:
            if hasattr(obj, s_name):
                sub_dof += _count_object_dof(getattr(obj, s_name), visited, depth + 1)
    return sub_dof


def _collect_neural_stats(
    obj: Any, visited: set[int], seen_params: set[int], stats: dict[str, Any], depth: int = 0
) -> None:
    """Walk object graph (including closures & __slots__) to separate frozen vs trainable real PyTorch params."""
    if obj is None or depth > 16 or isinstance(obj, (bool, int, float, str, bytes, np.ndarray)):
        return
    oid = id(obj)
    if oid in visited:
        return
    visited.add(oid)

    if _is_real_torch_module(obj):
        stats["has_torch_module"] = True
        for p in obj.parameters():
            pid = id(p)
            if pid in seen_params:
                continue
            seen_params.add(pid)
            numel = int(p.numel())
            if getattr(p, "requires_grad", True):
                stats["trainable_neural_params"] += numel
                try:
                    stats["l2_sq_sum"] += float(p.detach().float().pow(2).sum().item())
                except Exception:
                    pass
            else:
                stats["frozen_backbone_params"] += numel
        return

    if _is_real_torch_tensor(obj):
        pid = id(obj)
        if pid not in seen_params and (obj.is_floating_point() or obj.is_complex()):
            seen_params.add(pid)
            stats["trainable_neural_params"] += int(obj.numel())
        return

    if isinstance(obj, dict):
        for v in obj.values():
            _collect_neural_stats(v, visited, seen_params, stats, depth + 1)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for x in obj:
            _collect_neural_stats(x, visited, seen_params, stats, depth + 1)
    else:
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    _collect_neural_stats(cell.cell_contents, visited, seen_params, stats, depth + 1)
                except ValueError:
                    pass
        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            _collect_neural_stats(obj_dict, visited, seen_params, stats, depth + 1)
        slots = getattr(type(obj), "__slots__", ())
        if isinstance(slots, (list, tuple)):
            for s_name in slots:
                if hasattr(obj, s_name):
                    _collect_neural_stats(getattr(obj, s_name), visited, seen_params, stats, depth + 1)


def audit_effective_trainable_params(
    *,
    fitted: Any,
    reported_params: int,
    declared_modalities: list[str],
    observed_optimized_params: int = 0,
) -> dict[str, Any]:
    """Cross-check candidate's reported params against object introspection AND runtime optimizer witness."""
    visited: set[int] = set()
    introspected = _count_object_dof(fitted, visited)
    min_structural_floor = len(declared_modalities) + 1
    audited_floor = max(min_structural_floor, introspected, int(observed_optimized_params))
    effective = max(int(reported_params), int(audited_floor))

    n_stats: dict[str, Any] = {
        "has_torch_module": False,
        "trainable_neural_params": 0,
        "frozen_backbone_params": 0,
        "l2_sq_sum": 0.0,
    }
    _collect_neural_stats(fitted, set(), set(), n_stats)
    eff_neural_trainable = max(int(n_stats["trainable_neural_params"]), int(observed_optimized_params))

    return {
        "reported_trainable_params": int(reported_params),
        "audited_dof_floor": int(audited_floor),
        "observed_optimized_params": int(observed_optimized_params),
        "effective_trainable_params": int(effective),
        "underreported_inflated_by": max(0, int(effective) - int(reported_params)),
        "has_torch_module": bool(n_stats["has_torch_module"]),
        "trainable_neural_params": int(eff_neural_trainable),
        "frozen_backbone_params": int(n_stats["frozen_backbone_params"]),
        "param_l2_norm": round(float(math.sqrt(max(n_stats["l2_sq_sum"], 0.0))), 4),
    }
