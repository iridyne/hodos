# Hodos (ὁδός)

**Evidence-gated autonomous multimodal discovery & validation harness for clinical prediction.**

Part of the Classical Greek epistemic tooling series:
- **`Akribeia`** (ἀκρίβεια) — Precision & rigor
- **`Hodos`** (ὁδός) — Autonomous discovery & pathfinding across multimodal clinical hypotheses
- **`Kanon`** (κανών, planned rename for `research-kit`) — Methodological standards, shared statistical primitives, and publication governance

## Architecture (Control / Execution Split)

1. **Control Plane (100% owned, pure Python >= 3.11, macOS & Windows native)**:
   - `hodos.spec`: Problem/modality contract, Discovery vs Locked Confirmation hash-mutex interlock, and event-count ($E$) tiered governance (`Regime A/B/C`).
   - `hodos.store`: Atomic `frontier.sqlite` tracking node lineage, evaluations, budget ledger, and **Two-Track Pareto Frontier** (Most-Reliable Parsimonious Anchor + Frontier High-Novelty Champion).
   - `hodos.search`: Multi-path priority explorer, same-fold **paired incremental pruning**, and **Structural Novelty Gate** (AST + Spec fingerprint rejecting hyperparameter-tweak spam).
   - `hodos.grader`: Label-blind isolated subprocess runner + 5 fail-closed scientific anti-cheat probes (deterministic replay, validation batch invariance, functional modality ablation, cross-fold group leakage via `research-kit/src/shared`, and EPV check).
   - `hodos.freeze`: One-command export of any selected Pareto champion into a `research-kit`-compliant frozen `CONTRACT.json` experiment container.
2. **Execution Plane (Pluggable Workers)**:
   - `template` (`DeterministicTemplateWorker`): Zero-LLM deterministic baseline & component composition over `catalog/methods.yaml` (offline, fast, reproducible).
   - `dsh` / `codex` / `claude` / `opencode`: Thin CLI adapters invoking local coding agents without heavy proxies or Linux-only sandboxes.

## Quickstart

```bash
# Ensure both hodos/src and research-kit/src are on PYTHONPATH
export PYTHONPATH="/Users/yixian/Projects/hodos/src:/Users/yixian/Projects/research-kit/src"

python -m hodos init --spec search_spec.yaml --workdir ./runs/my_study
python -m hodos redteam --workdir ./runs/my_study
python -m hodos run --workdir ./runs/my_study --worker template --max-evals 16
python -m hodos tree --workdir ./runs/my_study
python -m hodos freeze --workdir ./runs/my_study --node <node_id> --out ../OAI/experiments/[YYYY-MM-DD]_frozen_candidate
```
