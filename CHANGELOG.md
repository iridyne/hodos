# Changelog

All notable changes to **Hodos** are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.1] - 2026-12-16

### Added
- Automated GitHub Actions CI (`.github/workflows/ci.yml`) running the full 29-test standalone suite across Python 3.11–3.13, lazy-import verification, self-locating AgentSkill launcher checks, and `dsh-hodos` ESM plugin / `npm pack` checks.
- Self-contained 60-second runnable quickstart script (`examples/quickstart_demo.py`) demonstrating `init → redteam (8/8) → run → tree (CeilingMonitor) → freeze → confirm (1× lock)` plus hard-blocking of a second confirmation attempt.
- One-click Google Colab notebook (`examples/hodos_60s_demo.ipynb`) and terminal walkthrough animation (`docs/assets/demo.gif`).
- `CITATION.cff` for GitHub native citation export and `CONTRIBUTING.md` contributor guidelines.

## [1.0.0] - 2026-12-16

### Added
- **Progressive Freedom Ladder (`L1 → L2 → L3`)**:
  - `L1` pure-CPU fast baseline & modality value discovery with exact Harrell/Riley EPV governance ($E/p \ge 5$).
  - `L2` PyTorch GPU (`mps`/`cuda`/`cpu`) `TorchMILWorker`, read-only `volume_ref` 3D imaging manifests, optional `MONAI`/`PEFT-LoRA`/LLRD clean-room recipes, and the 3-in-1 Neural Gate (frozen-vs-trainable parameter audit, Train-vs-OOF Overfit Gap Gate, and Epistemic Toll over `L1`).
  - `L3` multi-file `git worktree` deep grinding (`hodos grind`), zero-budget synthetic preflight (`hodos check-local`), detached-commit grading, single-writer tamper-proof ledger, MLE-STAR component ablation, Blum-Hardt Ladder quantized feedback, and unified 30-line `SandboxProvider` (Native + hardened Linux/WSL2 Docker GPU).
- **`CeilingMonitor`**: Data-ceiling radar combining 80%-power $\Delta_{\text{MDE}}$, cross-family OOF Spearman convergence, subject-grouped $k$NN Bayes-error floor, and an anytime-valid futility e-process (`GREEN` / `AMBER` / `RED`).
- **Irreversible Single-Reveal Confirmation (`hodos freeze` + `hodos confirm`)**: Merkle SHA-256 verification against both `CONTRACT.json` and `frontier.sqlite`, pre-read consumption receipt, cluster bootstrap CIs, and Studentized Romano-Wolf Max-$T$ testing.
- **Standalone Core (`src/hodos/_stats_compat.py`)**: Pure `numpy`/`scipy`/`scikit-learn` statistical fallback enabling 100% standalone operation with zero private dependencies.
- **22-Paper Epistemic Defense Literature Dossier** (`research/2026-12-16_validation_erosion_and_epistemic_defense/` with 28 verified BibTeX references).
- **DeepSeek Harness (`dsh`) Plugin & AgentSkills Packaging**: `package.json` (`dsh-hodos`), `cordis.patch.yml`, `dsh-plugin.js`, `skills/hodos/SKILL.md`, and self-locating `skills/hodos/scripts/hodos_run.py`.
- **Bilingual Documentation & Visual Identity**: `README.md`, `README_CN.md`, `docs/assets/banner.svg`, and `docs/assets/icon.png`.
