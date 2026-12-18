---
name: hodos
description: "临床预测多模态建模全生命周期引擎：L1 快速基线探索、L2 PyTorch/MONAI/LoRA 深度建模、L3 多文件 worktree 深磨（消融与 Ladder 抗侵蚀反馈）、数据极限雷达（CeilingMonitor）与单次核销终验。Evidence-gated clinical multimodal discovery (L1-L3), deep grinding, anti-validation-erosion defense, ceiling radar, and single-reveal confirmation."
license: Apache-2.0
metadata:
  version: "1.0.1"
  author: iridyne
---

# Hodos (ὁδός) — Progressive Clinical Prediction Discovery & Deep Grinding

Use this skill whenever the user is building, auditing, deep-grinding, or locking a **clinical prediction / biomedical multimodal model** (binary, survival, or competing-risk endpoints across tabular, longitudinal, 2.5D slice-bag MIL, or 3D raw medical volume modalities) and needs rigorous protection against **data leakage**, **validation erosion / adaptive overfitting**, and **score tampering**.

## Invocation

Run the bundled self-locating CLI wrapper from any working directory (no `PYTHONPATH` setup required):

```bash
python3 <skill_dir>/scripts/hodos_run.py <subcommand> [options]
```

If `hodos` is installed in the active Python environment, `hodos <subcommand>` works identically. Core `L1` requires only `numpy`, `scipy`, `scikit-learn`, and `pyyaml` (works completely standalone without private external libraries). Optional `L2/L3` GPU deep grinding uses `torch` (Apple Silicon MPS, Windows/Linux CUDA, or CPU) plus optional `monai`, `peft`, `timm`, and `nibabel`.

---

## Progressive Lifecycle (`L1 → L2 → L3 → Confirm`)

Follow this strict progression so every trial is accounted for in a single tamper-resistant audit chain:

### 1. Contract Interlock & Self-Audit (`init` → `redteam`)
1. Prepare `search_spec.yaml` declaring:
   - `discovery_bank_path` and `confirmation_bank_path` (physically distinct `.npz` files; verified by SHA-256 and zero subject-group overlap).
   - `endpoint_type` (`binary` | `survival` | `competing_risk`), `modalities` (`tabular` | `bag` | `volume_ref`), `clinical_cost`, and pre-declared clinical subgroups (`S_*`).
   - `volume_root` if using `volume_ref` read-only raw 2.5D/3D medical imaging paths.
2. Initialize and run the 8-probe anti-cheat self-audit before any modeling:
   ```bash
   python3 scripts/hodos_run.py init --spec search_spec.yaml --workdir ./runs/study
   python3 scripts/hodos_run.py redteam --workdir ./runs/study
   ```
   `redteam` verifies AST network/serialization blocking (including banning `torch.load(..., weights_only=False)`), env scrubbing, replay determinism, batch invariance, DoF smuggling, and `volume_ref` path-traversal rejection.

### 2. Early-Stage Fast Baseline & Modality Value (`L1`: `run`)
Establish an honest, parsimonious clinical floor before escalating complexity:
```bash
python3 scripts/hodos_run.py run --workdir ./runs/study --worker template --max-evals 16
```
- Enforces patient-level nested CV, Harrell/Riley EPV floor ($E/p \ge 5$), calibration checks, modality cost-benefit, and subgroup attribution.
- Produces Two-Track Pareto Champions: **Track 1** (parsimonious clinical floor) and **Track 2** (frontier multimodal candidate).

### 3. Mid-Stage GPU Neural & 3D Imaging (`L2`: `run --tier l2`)
When frozen tabular/pooled features plateau and raw 3D volumes, slice-level MIL, or longitudinal Siamese trajectories can close the representation gap:
```bash
python3 scripts/hodos_run.py run --workdir ./runs/study --tier l2 --worker torch_mil --max-evals 8
```
- Supports Apple Silicon MPS, Windows CUDA, and Linux CUDA natively.
- Enforces the **3-in-1 Neural Gate**:
  1. Frozen-vs-trainable parameter audit (prevents false EPV kills on frozen foundation backbones while capping trainable parameters).
  2. Train-vs-OOF Overfit Gap Gate.
  3. Escalating **Epistemic Toll** (neural candidates must clear a meaningful gain over the `L1` floor).
- Optional clean-room recipes in `hodos.workers.medical_recipes`: MONAI 3D medical transforms, PEFT/LoRA low-rank adapters, layer-wise learning-rate decay (LLRD), and offline `HODOS_PRETRAINED_CACHE`.

### 4. Late-Stage Deep Grinding (`L3`: `check-local` → `grind`)
When pushing toward the data ceiling with custom multi-file PyTorch architectures, composite clinical losses, or specialized fusion heads:
1. **Always debug at ZERO validation budget first** using synthetic-data preflight:
   ```bash
   python3 scripts/hodos_run.py check-local --workdir ./runs/study --lane lane_repr
   ```
   `check-local` validates AST rules, `hodos_entry.py` contract, tensor shapes, finite probabilities, and runtime crashes using synthetic noise — **zero real labels touched, zero trials charged**.
2. **Launch structured multi-file `git worktree` sprints**:
   ```bash
   python3 scripts/hodos_run.py grind \
     --workdir ./runs/study \
     --lanes 2 --sprints 1 --sprint-budget 3 \
     --worker builtin --sandbox auto
   ```
   - Each lane works in an isolated `git worktree`; the Control Plane grades only detached commits (`git worktree add --detach <commit>`) and enforces a **single-writer read-only ledger** (structurally immune to score-file tampering).
   - **Sandbox selection (`--sandbox`)**: `auto` selects `NativeSandboxProvider` on macOS (Apple Silicon MPS) / Windows CUDA and supports hardened `DockerGpuSandboxProvider` (`--network=none --read-only --pids-limit --gpus`) on Linux/WSL2.
   - **Anti-validation-erosion feedback**: returns **Blum-Hardt Ladder quantized feedback** + **MLE-STAR component ablation** (instead of 6-decimal validation scalars) and logs every real evaluation — including `--fast-screen-folds 2` rejects — 1:1 in `AUDIT_TRAIL.json`.

### 5. Data Ceiling Radar & Stop Governance (`tree`)
Check progress and whether further grinding is scientifically justified:
```bash
python3 scripts/hodos_run.py tree --workdir ./runs/study
```
Inspect the **`CeilingMonitor`** traffic light:
- **`GREEN_CONTINUE_GRIND`**: Meaningful headroom remains above $\Delta_{\text{MDE}}$ and model families still diverge.
- **`AMBER_ESCALATE_TIER`**: Current tier (`L1` or `L2`) has plateaued; escalate to `L2` or `L3` representation/architecture search.
- **`RED_CEILING_REACHED_STOP`**: Cross-family OOF predictions have converged, ensemble residual gain is below 80%-power $\Delta_{\text{MDE}}$, $k$NN Bayes-error floor is approached, or the anytime-valid futility e-process triggered. **Stop searching and proceed to `freeze` + `confirm`** — further hill-climbing only erodes validation integrity.

### 6. Pre-Confirmation Freeze & Irreversible Single-Reveal Confirmation (`freeze` → `confirm`)
1. Freeze the selected champion (works for both single-file `L1/L2` and multi-file `L3` Merkle code trees):
   ```bash
   python3 scripts/hodos_run.py freeze \
     --workdir ./runs/study \
     --node <selected_node_id> \
     --out ./containers/frozen_candidate
   ```
   Exports `CONTRACT.json`, `DECISION_BRIEF.md`, `AUDIT_TRAIL.json` (complete trial count $M$ for PROBAST+AI / TRIPOD+AI reporting), and the Merkle SHA-256 verified code bundle.
2. Execute **irreversible single-reveal confirmation** (runs **ONCE** per study):
   ```bash
   python3 scripts/hodos_run.py confirm \
     --workdir ./runs/study \
     --container ./containers/frozen_candidate \
     --n-boot 2000
   ```
   Verifies the Merkle code-tree SHA-256 against both `CONTRACT.json` and `frontier.sqlite`, writes the irreversible consumption receipt *before* loading locked labels, and reports cluster-bootstrap CIs plus Studentized Romano-Wolf Max-$T$ multiplicity-adjusted p-values.

---

## Non-Negotiable Epistemic Guardrails

1. **Never inspect, tune on, or summarize locked confirmation labels** before `hodos confirm`.
2. **Never burn real discovery budget on syntax/shape debugging** — always run `hodos check-local` first for `L3` worktree edits.
3. **Never weaken or bypass** `redteam`, AST network/pickle checks, `weights_only=True`, single-writer ledger isolation, or `confirm` single-reveal lock files.
4. **Always respect `RED_CEILING_REACHED_STOP`** unless the user introduces genuinely new clinical data/modalities or explicitly documents a scientific hypothesis override.
5. **Report exact trial accounting ($M$)** from `AUDIT_TRAIL.json` alongside every confirmed result so downstream manuscripts satisfy TRIPOD+AI, CLAIM, and PROBAST+AI standards.

---

## Command Reference

| Subcommand | Purpose | Consumes Discovery Budget? |
|---|---|---|
| `init` | Lock `search_spec.yaml`, verify Discovery/Confirmation hash & group disjointness | No |
| `redteam` | Run 8 security, AST, DoF-smuggling, determinism & `volume_ref` probes | No |
| `run` | Autonomous `L1` / `L2` discovery loop (`template`, `torch_mil`, `codex`, `claude`, `auto`) | Yes (1:1 logged) |
| `check-local` | Zero-budget synthetic preflight for `L3` multi-file worktree lanes | **No (0 budget)** |
| `grind` | `L3` multi-file `git worktree` sprints with Ladder feedback & MLE-STAR ablation | Yes (1:1 logged) |
| `tree` | Show frontier leaderboard, Two-Track champions & `CeilingMonitor` status light | No |
| `freeze` | Export Merkle-hashed candidate bundle, `CONTRACT.json`, `DECISION_BRIEF.md`, `AUDIT_TRAIL.json` | No |
| `confirm` | Irreversible single-reveal locked confirmation with Romano-Wolf Max-$T$ & cluster bootstrap | **Consumes lock-box (1× only)** |
