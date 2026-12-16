"""Comprehensive v0.2 tests: 1-SE Pareto, UCB diversity, resume, CLI sandbox & dry-check repair, 2.5D MIL, competing-risk, and single-reveal `hodos confirm`."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hodos.cli import main as hodos_main
from hodos.store import FrontierStore


def test_ucb_backbone_diversity_1se_pareto_and_exact_resume(tmp_path: Path):
    """Verify UCB evaluates multiple backbones, 1-SE Track 1 favors parsimony, and resume preserves OOF & pruning."""
    rng = np.random.default_rng(123)
    n = 420
    # Bilateral knees: 2 units per subject!
    groups = np.repeat(np.arange(1000, 1000 + n // 2, dtype=np.int64), 2)
    folds = groups % 4
    x_clin = rng.normal(size=(n, 4))
    x_xr = rng.normal(size=(n, 4))
    x_expensive_dup = x_xr + 0.02 * rng.normal(size=(n, 4))  # High redundancy, high cost!
    x_noise = rng.normal(size=(n, 4))
    logit = -0.8 + 0.9 * x_clin[:, 0] + 1.1 * x_xr[:, 0] - 0.6 * x_xr[:, 1]
    # Add realistic missingness correlated with noise to exercise missingness mask & confounder attribution
    x_clin[rng.uniform(size=x_clin.shape) < 0.10] = np.nan
    y = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-logit)))).astype(np.int64)

    disc_path = tmp_path / "disc.npz"
    conf_path = tmp_path / "conf.npz"
    np.savez(
        disc_path,
        y=y,
        groups=groups,
        folds=folds,
        X_clin=x_clin,
        X_xr=x_xr,
        X_exp_dup=x_expensive_dup,
        X_noise=x_noise,
        S_early_stage=(x_xr[:, 0] < 0.0).astype(np.int64),
        C_severity=x_xr[:, 0],
    )
    # Disjoint confirmation subjects
    n_c = 120
    g_c = np.repeat(np.arange(9000, 9000 + n_c // 2, dtype=np.int64), 2)
    xc_c = rng.normal(size=(n_c, 4))
    xx_c = rng.normal(size=(n_c, 4))
    yc = (rng.uniform(size=n_c) < (1.0 / (1.0 + np.exp(-(-0.8 + 0.9 * xc_c[:, 0] + 1.1 * xx_c[:, 0] - 0.6 * xx_c[:, 1]))))).astype(np.int64)
    np.savez(
        conf_path,
        y=yc,
        groups=g_c,
        folds=g_c % 2,
        X_clin=xc_c,
        X_xr=xx_c,
        X_exp_dup=xx_c + 0.02 * rng.normal(size=(n_c, 4)),
        X_noise=rng.normal(size=(n_c, 4)),
    )

    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "pareto_ucb_resume_study",
                "clinical_question": "Test UCB, 1-SE parsimony, and resume",
                "primary_endpoint": "tkr_event",
                "discovery_bank_path": str(disc_path),
                "locked_confirmation_path": str(conf_path),
                "modalities": [
                    {"name": "clin", "clinical_cost": 0.0, "is_anchor": True},
                    {"name": "xr", "clinical_cost": 0.10},
                    {"name": "exp_dup", "clinical_cost": 0.85},
                    {"name": "noise", "clinical_cost": 0.50},
                ],
                "allowed_backbones": ["l2_logistic", "elastic_net", "hist_gbdt"],
                "allowed_fusions": ["equal_late", "stacked_logit", "glm_orthogonal_residual"],
                "allowed_missingness": ["fold_median_plus_mask", "modality_dropout"],
                "max_evals": 16,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workdir = tmp_path / "work"
    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
    assert hodos_main(["redteam", "--workdir", str(workdir)]) == 0

    # Part 1: Run first 7 evaluations
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "7", "--quiet"]) == 0
    store = FrontierStore(workdir / "frontier.sqlite")
    assert store.count_real_evaluations() == 7

    # Part 2: Resume up to 14 evaluations — incumbent OOF must NOT be overwritten (d_auroc != 0 on later nodes!)
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "14", "--quiet"]) == 0
    rows = store.list_nodes_with_evals()
    evaluated = [r for r in rows if r.get("eval_id") is not None]
    assert len(evaluated) == 14

    # Verify UCB explored ALL 3 distinct backbones (including hist_gbdt without drycheck rejection!)
    backbones_evaluated = {r["backbone_family"] for r in evaluated}
    assert backbones_evaluated == {"l2_logistic", "elastic_net", "hist_gbdt"}, (
        f"Expected all 3 backbones evaluated, got {backbones_evaluated}"
    )

    # Verify resumed nodes kept valid non-zero d_auroc against n001 incumbent
    resumed_passed = [r for r in evaluated[7:] if r.get("hard_gates_passed") == 1]
    assert resumed_passed and any(abs(float(r["d_auroc"])) > 0.01 for r in resumed_passed)

    # Verify Confounder Attribution & Subgroup diagnostics populated
    det_sample = resumed_passed[0]["details"]
    assert "confounder_attribution" in det_sample
    assert "early_stage" in det_sample["confounder_attribution"]["subgroups"]

    # Verify 1-SE Two-Track Pareto avoids picking redundant expensive modality `exp_dup` (cost 0.85) for Track 1,
    # and NEVER selects PRUNED_NO_INCREMENTAL_GAIN nodes!
    pareto = store.compute_two_track_pareto()
    t1 = pareto["reliable_anchor"]
    t2 = pareto["frontier_champion"]
    assert t1 is not None and t2 is not None
    assert t1["status"] == "PASSED" and t2["status"] == "PASSED"
    assert t1["node_id"] != t2["node_id"]
    assert "exp_dup" not in t1["modalities"], f"Track 1 parsimony violated: picked expensive redundant {t1['modalities']}"

    # Freeze binary container & verify pre-receipt checks do NOT burn single-reveal lock, then run binary confirm!
    bin_container = tmp_path / "containers" / "bin_frozen"
    assert hodos_main(["freeze", "--workdir", str(workdir), "--node", t2["node_id"], "--out", str(bin_container)]) == 0
    audit_text = (bin_container / "evidence" / "AUDIT_TRAIL.json").read_text(encoding="utf-8")
    assert "REDACTED_LOCAL_PATH" in audit_text and str(disc_path) not in audit_text

    # Pre-receipt invalid n_boot MUST fail BEFORE writing locked_confirmation_consumed.json!
    with pytest.raises(ValueError, match="must be >= 100"):
        hodos_main(["confirm", "--workdir", str(workdir), "--container", str(bin_container), "--n-boot", "10"])
    assert not (workdir / "locked_confirmation_consumed.json").exists()

    # Pre-receipt comparator code tamper MUST also fail BEFORE burning single-reveal lock!
    comp_files = list((bin_container / "code" / "comparators").glob("*.py"))
    assert comp_files
    orig_comp = comp_files[0].read_text(encoding="utf-8")
    comp_files[0].write_text(orig_comp + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="TAMPER DETECTED: comparator"):
        hodos_main(["confirm", "--workdir", str(workdir), "--container", str(bin_container), "--n-boot", "200"])
    assert not (workdir / "locked_confirmation_consumed.json").exists()
    comp_files[0].write_text(orig_comp, encoding="utf-8")

    # Valid single-reveal binary confirmation writes exact lowercase receipt & completes
    assert hodos_main(["confirm", "--workdir", str(workdir), "--container", str(bin_container), "--n-boot", "200"]) == 0
    assert (workdir / "locked_confirmation_consumed.json").is_file()
    bin_res = json.loads((bin_container / "evidence" / "results" / "CONFIRMATION_RESULTS.json").read_text(encoding="utf-8"))
    assert bin_res["endpoint_type"] == "binary"
    assert bin_res["status"] == "LOCKED_CONFIRMATION_COMPLETE"
    assert bin_res["arms"][t2["node_id"]]["auroc"]["value"] > 0.65
    assert "studentized_max_t_adjusted_p_value" in bin_res["multiplicity_and_null_audit"]


def test_cli_worker_staging_sandbox_env_scrub_and_zero_budget_drycheck_repair(tmp_path: Path):
    """Verify CLI agent runs outside workdir, sees zero host secrets or raw validation scores, and repairs Turn-1 bugs at 0 budget cost."""
    rng = np.random.default_rng(77)
    n = 240
    groups = np.arange(100, 100 + n, dtype=np.int64)
    folds = groups % 4
    xc = rng.normal(size=(n, 3))
    xi = rng.normal(size=(n, 3))
    y = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-(0.9 * xc[:, 0] + 1.0 * xi[:, 0]))))).astype(np.int64)
    disc_path = tmp_path / "disc.npz"
    np.savez(disc_path, y=y, groups=groups, folds=folds, X_clinical=xc, X_imaging=xi)

    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "cli_sandbox_repair_test",
                "clinical_question": "Verify sandbox & zero-budget repair",
                "primary_endpoint": "event",
                "discovery_bank_path": str(disc_path),
                "modalities": [
                    {"name": "clinical", "clinical_cost": 0.0, "is_anchor": True},
                    {"name": "imaging", "clinical_cost": 0.2},
                ],
                "allowed_backbones": ["l2_logistic"],
                "allowed_fusions": ["equal_late"],
                "max_evals": 3,
                "drycheck_max_retries": 2,
                "score_blind_proposer": True,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workdir = tmp_path / "work_cli"

    # Mock CLI agent verifying sandbox boundaries + deliberately failing Turn 1 of node 2 with banned `import os`, then repairing!
    mock_cli = tmp_path / "mock_agent.py"
    mock_cli.write_text(
        "#!" + sys.executable + """
import json, os, sys
from pathlib import Path

prompt = sys.argv[-1]
cwd = Path.cwd().resolve()

# 1. CWD MUST be an isolated staging dir outside `workdir`, so ../../search_spec_path.txt MUST NOT exist!
assert not (cwd.parent.parent / "search_spec_path.txt").exists(), "SANDBOX BREACH: reached workdir!"
assert (cwd / "schema_stub.json").is_file(), "Missing schema_stub.json in stage"

# 2. Unrelated host secret MUST be scrubbed!
assert "UNRELATED_HOST_DB_PASSWORD" not in os.environ, "ENV BREACH: host secret leaked to CLI worker!"

# 3. Score-blind check: exact 4-decimal parent AUROC must NOT appear in prompt!
if "Parent baseline code" in prompt:
    assert "exact scores withheld" in prompt

stub = json.loads((cwd / "schema_stub.json").read_text(encoding="utf-8"))
mods = stub["modalities"]

# Simulate a Turn-1 AST violation when first proposing multimodal node, repaired automatically on repair call!
if len(mods) == 2 and "failed Hodos's zero-budget synthetic dry-check" not in prompt:
    Path("candidate.py").write_text(
        "import os, numpy as np\\n"
        f"def get_spec(): return {{'modalities': {mods!r}, 'trainable_parameter_count': 4}}\\n"
        "def fit(tb, seed): return {'ok': os.getcwd()}\\n"
        "def predict_proba(m, vb): return np.full(len(vb['X_clinical']), 0.5)\\n",
        encoding="utf-8",
    )
    sys.exit(0)

# Clean leak-free candidate actively using all declared modalities & verifying undeclared modalities are absent!
Path("candidate.py").write_text(
    "import numpy as np\\n"
    "from sklearn.linear_model import LogisticRegression\\n"
    f"MODS = {mods!r}\\n"
    "def get_spec(): return {'modalities': MODS}\\n"
    "def fit(tb, seed):\\n"
    "    for k in list(tb.keys()):\\n"
    "        if k.startswith('X_') and k[2:] not in MODS:\\n"
    "            raise RuntimeError(f'UNDECLARED_MODALITY_LEAKED_TO_FIT:{k}')\\n"
    "    y = np.asarray(tb['y'], dtype=np.int64)\\n"
    "    preps, mats = {}, []\\n"
    "    for m in MODS:\\n"
    "        X = np.asarray(tb[f'X_{m}'], dtype=np.float64)\\n"
    "        med = np.where(np.isfinite(np.nanmedian(X, axis=0)), np.nanmedian(X, axis=0), 0.0)\\n"
    "        Xi = np.where(np.isnan(X), med, X)\\n"
    "        mu, sd = np.mean(Xi, axis=0), np.where(np.std(Xi, axis=0) > 1e-8, np.std(Xi, axis=0), 1.0)\\n"
    "        preps[m] = (med, mu, sd)\\n"
    "        mats.append((Xi - mu) / sd)\\n"
    "    Xa = np.hstack(mats)\\n"
    "    clf = LogisticRegression(C=0.5, max_iter=300, random_state=seed).fit(Xa, y)\\n"
    "    return {'preps': preps, 'clf': clf, 'trainable_parameter_count': Xa.shape[1] + 1}\\n"
    "def predict_proba(model, vb):\\n"
    "    for k in list(vb.keys()):\\n"
    "        if k.startswith('X_') and k[2:] not in MODS:\\n"
    "            raise RuntimeError(f'UNDECLARED_MODALITY_LEAKED_TO_PREDICT:{k}')\\n"
    "    mats = []\\n"
    "    for m in MODS:\\n"
    "        med, mu, sd = model['preps'][m]\\n"
    "        X = np.asarray(vb[f'X_{m}'], dtype=np.float64)\\n"
    "        mats.append((np.where(np.isnan(X), med, X) - mu) / sd)\\n"
    "    return np.clip(model['clf'].predict_proba(np.hstack(mats))[:, 1], 1e-6, 1.0 - 1e-6)\\n",
    encoding="utf-8",
)
""",
        encoding="utf-8",
    )
    mock_cli.chmod(mock_cli.stat().st_mode | stat.S_IXUSR)

    os.environ["UNRELATED_HOST_DB_PASSWORD"] = "TOP_SECRET_DO_NOT_LEAK"
    try:
        assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
        assert (
            hodos_main(
                [
                    "run",
                    "--workdir",
                    str(workdir),
                    "--worker",
                    "codex",
                    "--worker-cmd",
                    str(mock_cli),
                    "--max-evals",
                    "3",
                    "--quiet",
                ]
            )
            == 0
        )
    finally:
        os.environ.pop("UNRELATED_HOST_DB_PASSWORD", None)

    store = FrontierStore(workdir / "frontier.sqlite")
    rows = store.list_nodes_with_evals()
    # All 3 nodes (clinical, imaging, clinical+imaging) should have PASSED, and n003 repair consumed ZERO extra eval budget!
    assert store.count_real_evaluations() == 3
    assert all(r["status"] == "PASSED" for r in rows)
    assert (workdir / "candidates" / "n003" / "codex_repair_1.log").is_file()


def test_2p5d_slice_bag_mil_siamese_delta_and_glm_orthogonal_residual(tmp_path: Path):
    """Simulate longitudinal 0m + 24m 3D MRI slice bags (N, S, D) where focal slice progression drives outcome."""
    rng = np.random.default_rng(2027)
    n = 320
    s_slices = 10
    d_emb = 8
    groups = np.arange(500, 500 + n, dtype=np.int64)
    folds = groups % 4

    x_clin = rng.normal(size=(n, 4))
    mri_0m = rng.normal(0.0, 0.7, size=(n, s_slices, d_emb))
    # True 2-year cartilage focal lesion progression sits on central joint slices 4..5!
    focal_prog = rng.normal(0.0, 1.2, size=(n, 2))
    mri_24m = mri_0m + 0.15 * rng.normal(size=(n, s_slices, d_emb))
    mri_24m[:, 4, 0] += focal_prog[:, 0] + 0.4 * x_clin[:, 0]  # Collinear + orthogonal progression!
    mri_24m[:, 5, 1] += focal_prog[:, 1]

    mask_mri = np.ones((n, s_slices), dtype=np.float64)
    mask_mri[:, -2:] = (rng.uniform(size=(n, 2)) > 0.3).astype(np.float64)  # Variable valid slice counts
    z_coords = np.tile(np.linspace(-1.0, 1.0, s_slices), (n, 1))

    logit = -0.5 + 0.8 * x_clin[:, 0] + 1.3 * focal_prog[:, 0] + 1.1 * focal_prog[:, 1]
    y = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-logit)))).astype(np.int64)

    disc_path = tmp_path / "longitudinal_mil_sim_disc.npz"
    np.savez(
        disc_path,
        y=y,
        groups=groups,
        folds=folds,
        X_clinical_t0=x_clin,
        X_mri_dess_0m=mri_0m,
        M_mri_dess_0m=mask_mri,
        Z_mri_dess_0m=z_coords,
        X_mri_dess_24m=mri_24m,
        M_mri_dess_24m=mask_mri,
        Z_mri_dess_24m=z_coords,
        S_early_kl01=(x_clin[:, 0] < 0.0).astype(np.int64),
    )

    spec_path = tmp_path / "spec_mil.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "Longitudinal_2p5D_Siamese_MIL_Sim",
                "clinical_question": "Does 0->24m 2.5D DESS slice-bag Siamese MIL add incremental value over baseline clinical?",
                "primary_endpoint": "post_24m_tkr",
                "discovery_bank_path": str(disc_path),
                "modalities": [
                    {"name": "clinical_t0", "clinical_cost": 0.0, "is_anchor": True, "kind": "tabular"},
                    {"name": "mri_dess_0m", "clinical_cost": 0.40, "kind": "bag"},
                    {"name": "mri_dess_24m", "clinical_cost": 0.45, "kind": "bag", "temporal_pair_of": "mri_dess_0m"},
                ],
                "temporal_policies": ["siamese_delta_mil", "two_point_0_24m"],
                "allowed_backbones": ["l2_logistic", "gated_attention_mil"],
                "allowed_fusions": ["glm_orthogonal_residual", "conditional_residual_anchor", "equal_late"],
                "max_evals": 10,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workdir = tmp_path / "work_mil"
    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
    assert hodos_main(["redteam", "--workdir", str(workdir)]) == 0
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "10", "--quiet"]) == 0

    store = FrontierStore(workdir / "frontier.sqlite")
    pareto = store.compute_two_track_pareto()
    champ = pareto["frontier_champion"]
    inc = store.get_node("n001")
    assert champ is not None and inc is not None
    assert "mri_dess_24m" in champ["modalities"]
    assert float(champ["auroc"]) > float(inc["auroc"]) + 0.08


def test_competing_risk_survival_and_single_reveal_confirm_lock(tmp_path: Path):
    """Simulate competing-risk time-to-event vs death + irreversible single-reveal `hodos confirm`."""
    rng = np.random.default_rng(999)

    def _make_cr_cohort(n: int, g_start: int, n_folds: int):
        groups = np.repeat(np.arange(g_start, g_start + n // 2, dtype=np.int64), 2)
        folds = groups % n_folds
        x_clin = rng.normal(size=(n, 4))
        x_xr = rng.normal(size=(n, 4))
        eta_tkr = 0.7 * x_clin[:, 0] + 1.1 * x_xr[:, 0] - 0.5 * x_xr[:, 1]
        eta_death = 0.6 * x_clin[:, 1]
        t_tkr = rng.exponential(scale=1800.0 * np.exp(-0.65 * eta_tkr)) + 20.0
        t_death = rng.exponential(scale=2600.0 * np.exp(-0.5 * eta_death)) + 30.0
        t_cens = rng.uniform(900.0, 2800.0, size=n)

        obs_t = np.minimum(np.minimum(t_tkr, t_death), t_cens)
        ev_tkr = ((t_tkr <= t_death) & (t_tkr <= t_cens)).astype(np.int64)
        ev_death = ((t_death < t_tkr) & (t_death <= t_cens)).astype(np.int64)
        return {
            "time": obs_t,
            "event": ev_tkr,
            "competing_event": ev_death,
            "groups": groups,
            "folds": folds,
            "X_clinical_t0": x_clin,
            "X_xray_0_24m": x_xr,
        }

    disc_path = tmp_path / "cr_disc.npz"
    conf_path = tmp_path / "cr_conf.npz"
    np.savez(disc_path, **_make_cr_cohort(360, 1000, 4))
    np.savez(conf_path, **_make_cr_cohort(160, 8000, 2))

    spec_path = tmp_path / "spec_cr.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "CompetingRisk_TimeToEvent_Sim",
                "clinical_question": "Competing-risk prediction of post-24m TKR accounting for pre-TKR mortality",
                "primary_endpoint": "time_to_tkr_competing_death",
                "endpoint_type": "competing_risk",
                "eval_horizons": [730.0, 1460.0],
                "discovery_bank_path": str(disc_path),
                "locked_confirmation_path": str(conf_path),
                "modalities": [
                    {"name": "clinical_t0", "clinical_cost": 0.0, "is_anchor": True},
                    {"name": "xray_0_24m", "clinical_cost": 0.2},
                ],
                "allowed_backbones": ["l2_logistic", "hist_gbdt"],
                "allowed_fusions": ["equal_late", "glm_orthogonal_residual"],
                "max_evals": 6,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workdir = tmp_path / "work_cr"
    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
    assert hodos_main(["redteam", "--workdir", str(workdir)]) == 0
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "6", "--quiet"]) == 0
    assert hodos_main(["tree", "--workdir", str(workdir)]) == 0

    store = FrontierStore(workdir / "frontier.sqlite")
    pareto = store.compute_two_track_pareto()
    champ_id = pareto["frontier_champion"]["node_id"]

    container_dir = tmp_path / "containers" / "frozen_cr"
    assert hodos_main(["freeze", "--workdir", str(workdir), "--node", champ_id, "--out", str(container_dir)]) == 0
    assert (container_dir / "DECISION_BRIEF.md").is_file()
    assert (container_dir / "evidence" / "AUDIT_TRAIL.json").is_file()

    # Single-reveal Locked Confirmation MUST succeed once (use n_boot=200 for fast unit test)
    assert (
        hodos_main(["confirm", "--workdir", str(workdir), "--container", str(container_dir), "--n-boot", "200"])
        == 0
    )
    res_json = json.loads((container_dir / "evidence" / "results" / "CONFIRMATION_RESULTS.json").read_text(encoding="utf-8"))
    assert res_json["status"] == "LOCKED_CONFIRMATION_COMPLETE"
    assert res_json["arms"][champ_id]["c_index"]["value"] > 0.65
    assert (container_dir / "CONFIRMATION_REPORT.md").is_file()

    # Second attempt to run `hodos confirm` (even on a newly frozen container from the same study!) MUST fail closed!
    with pytest.raises(RuntimeError, match="SINGLE_REVEAL_ALREADY_CONSUMED"):
        hodos_main(["confirm", "--workdir", str(workdir), "--container", str(container_dir), "--n-boot", "200"])

    other_container = tmp_path / "containers" / "frozen_cr_second_try"
    assert hodos_main(["freeze", "--workdir", str(workdir), "--node", "n001", "--out", str(other_container)]) == 0
    with pytest.raises(RuntimeError, match="SINGLE_REVEAL_ALREADY_CONSUMED"):
        hodos_main(["confirm", "--workdir", str(workdir), "--container", str(other_container), "--n-boot", "200"])


def test_guard_dof_smuggling_ast_allowlist_and_pruned_pareto_exclusion(tmp_path: Path):
    """Regression suite for Gemini Carbon security/statistical audit fixes (AST allowlist, DoF smuggling, novelty, Pareto)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    from hodos.grader.guard import audit_candidate_ast, audit_effective_trainable_params
    from hodos.search.novelty import check_structural_novelty

    # 1. Strict AST module allowlist & reflection/dunder bans
    for bad_src in [
        "import builtins\n",
        "import io\n",
        "import ctypes\n",
        "from . import helper\n",
        "x = getattr(a, 'open')\n",
        "y = a.__class__.__bases__\n",
        "z = open('/etc/passwd')\n",
    ]:
        verdict = audit_candidate_ast(bad_src)
        assert not verdict.ok, f"Expected AST guard to reject: {bad_src!r}"

    good_verdict = audit_candidate_ast(
        "import numpy as np\nfrom sklearn.linear_model import LogisticRegression\ndef fit(tb, s): return {}\n"
    )
    assert good_verdict.ok

    # 2. Exhaustive DoF auditor catches MLPClassifier, SVC, unregularized GBDT, and smuggled weights inside `preps`!
    rng = np.random.default_rng(42)
    X_toy = rng.normal(size=(160, 6))
    y_toy = rng.integers(0, 2, size=160)
    mlp = MLPClassifier(hidden_layer_sizes=(16,), solver="lbfgs", max_iter=200, random_state=0).fit(X_toy, y_toy)
    svc = SVC(kernel="rbf", C=1.0).fit(X_toy, y_toy)
    reg_gbdt = HistGradientBoostingClassifier(
        max_depth=3, max_leaf_nodes=10, min_samples_leaf=12, l2_regularization=6.0, learning_rate=0.05, max_iter=100, random_state=0
    ).fit(X_toy, y_toy)
    overfit_gbdt = HistGradientBoostingClassifier(
        max_depth=12, max_leaf_nodes=31, min_samples_leaf=2, l2_regularization=0.0, learning_rate=0.3, max_iter=80, random_state=0
    ).fit(X_toy, y_toy)

    reg_dof = audit_effective_trainable_params(fitted={"clf": reg_gbdt}, reported_params=9, declared_modalities=["clin"])
    overfit_dof = audit_effective_trainable_params(fitted={"clf": overfit_gbdt}, reported_params=9, declared_modalities=["clin"])
    assert reg_dof["effective_trainable_params"] <= 16, f"Regularized GBDT over-penalized: {reg_dof}"
    assert overfit_dof["effective_trainable_params"] >= 80, f"Unregularized GBDT missed: {overfit_dof}"

    smuggled_model = {
        "preps": {
            "clin": {
                "med": np.zeros(6),
                "smuggled_mlp": mlp,
                "smuggled_3d": rng.normal(size=(4, 4, 4)),
            },
            "smuggled_svc": svc,
        },
        "trainable_parameter_count": 2,
    }
    dof_audit = audit_effective_trainable_params(
        fitted=smuggled_model,
        reported_params=2,
        declared_modalities=["clin"],
    )
    assert dof_audit["effective_trainable_params"] >= 150, f"Smuggled DoF missed: {dof_audit}"
    assert dof_audit["underreported_inflated_by"] >= 148

    # 3. Structural novelty blocks cross-spec exact executable duplicates on the same modality set + non-inflated seed distance
    code_a = (
        "import numpy as np\n"
        "def get_spec(): return {'fusion': 'equal_late'}\n"
        "def fit(tb, seed): return {'w': np.mean(tb['X_clin'], axis=0)}\n"
    )
    code_b_noop_label = (
        "import numpy as np\n"
        "def get_spec(): return {'fusion': 'modality_dropout_gate'}\n"
        "def fit(tb, seed): return {'w': np.mean(tb['X_clin'], axis=0)}\n"
    )
    d1 = check_structural_novelty(
        source_code=code_a,
        spec_tokens={"MOD:clin", "FUS:equal_late"},
        existing_ast_signatures=[],
    )
    assert d1.accepted and d1.min_distance == pytest.approx(0.05)

    d2 = check_structural_novelty(
        source_code=code_b_noop_label,
        spec_tokens={"MOD:clin", "FUS:modality_dropout_gate"},
        existing_ast_signatures=[("n001", d1.ast_signature)],
    )
    assert not d2.accepted and "exact_executable_duplicate" in d2.reason

    # 4. FrontierStore NEVER picks PRUNED_NO_INCREMENTAL_GAIN for Track 1 or Track 2
    st = FrontierStore(tmp_path / "pareto_test.sqlite")
    st.add_node(
        node_id="n001",
        parent_id=None,
        modalities=["clin"],
        temporal_policy="t0_only",
        backbone_family="l2_logistic",
        fusion_head="none",
        missingness_policy="fold_median_plus_mask",
        spec_signature="s1",
        status="PASSED",
    )
    st.update_node("n001", ast_signature=d1.ast_signature, novelty_score=0.05)
    st.record_evaluation(
        "n001",
        {
            "hard_gates_passed": True,
            "auroc": 0.750,
            "brier_score": 0.180,
            "log_loss": 0.520,
            "cal_slope": 1.01,
            "d_auroc": 0.0,
            "d_brier": 0.0,
            "d_log_loss": 0.0,
            "fold_std_ll": 0.015,
            "epv": 25.0,
            "epv_tier": "COMFORTABLE",
            "modality_cost": 0.0,
            "trainable_params": 5,
            "utility_score": 0.75,
        },
    )
    st.add_node(
        node_id="n002",
        parent_id="n001",
        modalities=["clin", "noise"],
        temporal_policy="t0_only",
        backbone_family="hist_gbdt",
        fusion_head="stacked_logit",
        missingness_policy="modality_dropout",
        spec_signature="s2",
        status="PRUNED_NO_INCREMENTAL_GAIN",
    )
    st.update_node("n002", ast_signature="DIFF_SIG", novelty_score=0.55)
    st.record_evaluation(
        "n002",
        {
            "hard_gates_passed": True,
            "auroc": 0.753,
            "brier_score": 0.179,
            "log_loss": 0.519,
            "cal_slope": 1.00,
            "d_auroc": 0.003,
            "d_brier": 0.001,
            "d_log_loss": 0.001,
            "fold_std_ll": 0.015,
            "epv": 20.0,
            "epv_tier": "COMFORTABLE",
            "modality_cost": 0.5,
            "trainable_params": 10,
            "utility_score": 0.78,
        },
    )
    res_pareto = st.compute_two_track_pareto()
    assert res_pareto["reliable_anchor"]["node_id"] == "n001"
    assert res_pareto["frontier_champion"]["node_id"] == "n001"


def test_pure_survival_extra_trees_dropout_gate_and_paperscout(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Exercise pure right-censored `survival` endpoint, `extra_trees`, `modality_dropout_gate`, and plateau `PaperScout`."""
    from hodos.workers.scout import generate_quarantined_scout_proposals

    rng = np.random.default_rng(31415)
    n = 280
    groups = np.arange(2000, 2000 + n, dtype=np.int64)
    folds = groups % 4
    x_clin = rng.normal(size=(n, 4))
    x_bio = rng.normal(size=(n, 4))
    eta = 0.85 * x_clin[:, 0] + 0.95 * x_bio[:, 0]
    t_ev = rng.exponential(scale=1200.0 * np.exp(-0.6 * eta)) + 15.0
    t_cens = rng.uniform(600.0, 2200.0, size=n)
    obs_t = np.minimum(t_ev, t_cens)
    ev = (t_ev <= t_cens).astype(np.int64)

    disc_path = tmp_path / "surv_disc.npz"
    np.savez(disc_path, time=obs_t, event=ev, groups=groups, folds=folds, X_clin=x_clin, X_bio=x_bio)

    spec_path = tmp_path / "spec_surv.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "pure_survival_scout_test",
                "clinical_question": "Test pure survival endpoint, extra_trees, modality_dropout_gate, and PaperScout",
                "primary_endpoint": "progression_free_survival",
                "endpoint_type": "survival",
                "eval_horizons": [365.0, 730.0],
                "discovery_bank_path": str(disc_path),
                "modalities": [
                    {"name": "clin", "clinical_cost": 0.0, "is_anchor": True},
                    {"name": "bio", "clinical_cost": 0.25},
                ],
                "allowed_backbones": ["l2_logistic", "extra_trees"],
                "allowed_fusions": ["equal_late", "modality_dropout_gate"],
                "plateau_scout_steps": 1,
                "max_evals": 6,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workdir = tmp_path / "work_surv"
    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
    capsys.readouterr()
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "6", "--quiet"]) == 0
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["paper_scout_triggers"] >= 1
    assert run_summary["drycheck_rejections"] == 0

    store = FrontierStore(workdir / "frontier.sqlite")
    rows = store.list_nodes_with_evals()
    evaluated = [r for r in rows if r.get("eval_id") is not None]
    assert len(evaluated) == 6
    assert any(r["backbone_family"] == "extra_trees" for r in evaluated)
    assert any(r["fusion_head"] == "modality_dropout_gate" for r in evaluated)
    passed = [r for r in evaluated if r["hard_gates_passed"] == 1]
    assert passed and max(float(r["auroc"]) for r in passed) > 0.65
    # Verify PaperScout & explorer strictly respect spec's allowed_backbones / allowed_fusions even under confounder tags!
    for r in evaluated:
        assert r["backbone_family"] in {"l2_logistic", "extra_trees"}
        if len(r["modalities"]) >= 2:
            assert r["fusion_head"] in {"equal_late", "modality_dropout_gate"}
        else:
            assert r["fusion_head"] == "none"

    direct_props = generate_quarantined_scout_proposals(
        best_row=passed[0],
        all_modalities=["clin", "bio"],
        allowed_backbones=["l2_logistic", "extra_trees"],
        allowed_fusions=["equal_late", "modality_dropout_gate"],
        allowed_missingness=["fold_median_plus_mask"],
        allowed_temporal=["static_t0"],
        n_events=180,
        has_bag_modality=False,
        temporal_pairs={},
        endpoint_type="survival",
        confounder_tags=["HIGH_MODALITY_REDUNDANCY", "HIGH_MISSINGNESS_ERROR_DRIFT"],
        catalog={},
        seen_spec_check_fn=lambda _p: False,
    )
    assert direct_props
    for p in direct_props:
        assert p["backbone_family"] in {"l2_logistic", "extra_trees"}
        assert p["fusion_head"] in {"equal_late", "modality_dropout_gate", "none"}
