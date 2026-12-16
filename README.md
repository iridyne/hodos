<p align="center">
  <img src="docs/assets/banner.svg" alt="Hodos — Evidence-Gated Clinical Multimodal Discovery, L1-L3 Deep Grinding, and Single-Reveal Confirmation" width="100%"/>
</p>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/iridyne/hodos/actions/workflows/ci.yml"><img src="https://github.com/iridyne/hodos/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://colab.research.google.com/github/iridyne/hodos/blob/main/examples/hodos_60s_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11-3.14"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Core-Standalone%20(Zero%20Heavy%20Deps)-2ea44f?style=flat-square" alt="Standalone Core"/></a>
  <a href="dsh-plugin.js"><img src="https://img.shields.io/badge/DSH%20Plugin-dsh--hodos-0969da?style=flat-square" alt="DSH Plugin"/></a>
  <a href="skills/hodos/SKILL.md"><img src="https://img.shields.io/badge/AgentSkills-Claude%20Code%20%7C%20Codex%20%7C%20DSH-6f42c1?style=flat-square" alt="AgentSkills"/></a>
  <a href="research/2026-12-16_validation_erosion_and_epistemic_defense/README.md"><img src="https://img.shields.io/badge/Evidence-22%20Papers%20%7C%2028%20BibTeX-d29922?style=flat-square" alt="22-Paper Literature Backing"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="#why-hodos">Why Hodos</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#progressive-freedom-ladder-l1--l2--l3">L1→L3 Ladder</a> ·
  <a href="#how-hodos-compares">Comparison</a> ·
  <a href="#scientific-backing--five-runtime-defense-layers">Scientific Backing</a> ·
  <a href="#what-hodos-will-not-do">Boundaries</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Why Hodos

**ImageNet survived thousands of public leaderboard evaluations. A 200-patient clinical cohort cannot survive fifty.**

Feldman, Frostig & Hardt (*ICML* 2019) proved that worst-case adaptive overfitting from validation/test reuse scales as $\tilde{O}(k / (m \cdot n))$ — where $k$ is the number of adaptive model-selection iterations, $m$ is the number of classes, and $n$ is sample size:

| Regime | Classes ($m$) | Eval Samples ($n$) | $m \cdot n$ | Adaptive Iterations ($k$) | Typical Outcome |
|---|---:|---:|---:|---:|---|
| **ImageNet** (Recht / Roelofs *ICML/NeurIPS* 2019) | $1{,}000$ | $50{,}000$ | $5 \times 10^7$ | $\sim 10^3$ | Distribution shift dominates; modest adaptive bias |
| **Clinical Cohort** (Binary / Survival) | $2$ | $120\text{–}350$ | $2.4\times 10^2 \text{–} 7\times 10^2$ | $50\text{–}200$ (human or agent) | **$10^5\times$ smaller $m \cdot n$** — severe AUC inflation & calibration collapse |

When unconstrained AutoML or autonomous coding agents hill-climb local clinical cross-validation:
- **9%–13% absolute validation-to-test drop** from autonomous agent hill-climbing (Toledo et al. / AIRA-Dojo, *NeurIPS* 2025).
- **294 papers across 17 fields** undermined by data leakage; fixing leakage collapsed complex ML back to logistic regression (Kapoor & Narayanan, *Patterns* 2023).
- **0 out of 62 deeply audited** COVID-19 imaging AI models were clinically deployable due to leakage and bias (Roberts et al., *Nature Machine Intelligence* 2021).
- **Multi-center generalization gaps** persisted across **130 FDA-cleared AI devices** (Wu et al., *Nature Medicine* 2021).

**Hodos (ὁδός)** gives clinical ML researchers and coding agents **the full early-to-late modeling freedom** — from 2-minute tabular/slice-bag floors (`L1`), to GPU PyTorch/MONAI/LoRA (`L2`), to multi-file `git worktree` deep grinding (`L3`) — inside a **single-writer, tamper-proof epistemic firewall** that quantizes validation feedback, monitors your data's statistical ceiling, and locks external confirmation behind an irreversible single-reveal gate.

---

## Quick Start

### Option 1 — DeepSeek Harness (`dsh`) Plugin or Coding Agent Skill

```bash
# DeepSeek Harness (dsh) — zero-build ESM plugin
dsh plugin add https://github.com/iridyne/hodos

# Or any AgentSkills-compatible agent (Claude Code / Codex / Cursor)
npx skills add https://github.com/iridyne/hodos
```

Or copy one sentence directly into your agent chat:

> `Use the hodos skill to initialize a leakage-audited L1 baseline, check the data ceiling, and only escalate to L2/L3 deep grinding if headroom exists.`

### Option 2 — Standalone Python CLI & Library

`Hodos` runs completely standalone with minimal core dependencies (`numpy`, `scipy`, `scikit-learn`, `pyyaml`) on Python 3.11–3.14. Deep-learning and 3D medical imaging libraries are strictly optional extras:

```bash
# Core L1 discovery, redteam audit, ceiling monitor, freeze & single-reveal confirm
pip install git+https://github.com/iridyne/hodos.git

# Optional L2/L3 GPU deep grinding (PyTorch MPS/CUDA + MONAI + PEFT/LoRA + timm + nibabel)
pip install "hodos[deep] @ git+https://github.com/iridyne/hodos.git"

# Reproduce the 60-second clinical firewall demo locally (zero external data needed)
python examples/quickstart_demo.py
```

### Live 60-Second Walkthrough (`redteam → run → tree → confirm → 2nd unlock blocked`)

<p align="center">
  <img src="docs/assets/demo.gif" alt="Hodos 60-second CLI walkthrough: 8/8 redteam anti-cheat probes, L1 discovery, CeilingMonitor, single-reveal confirmation, and permanent blocking of a 2nd unlock" width="88%"/>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/iridyne/hodos/blob/main/examples/hodos_60s_demo.ipynb"><b>▶ Run this exact 60-second demo in Google Colab (zero local install)</b></a> ·
  <a href="examples/quickstart_demo.py">Source script</a>
</p>

---

## Architecture

```mermaid
flowchart LR
    DATA["Discovery Pool (.npz) + Read-Only volume_ref"] --> INIT["init & redteam (8 Anti-Cheat Probes)"]
    INIT --> L1["L1 Fast Floor (CPU · EPV >= 5 · Modality Value)"]
    L1 --> L2["L2 Deep Modeling (PyTorch MPS/CUDA · MIL · MONAI · LoRA)"]
    L2 --> L3["L3 Worktree Deep Grind (check-local 0-Budget · Detached Commit)"]
    L3 --> FEEDBACK["Anti-Erosion Feedback (Blum-Hardt Ladder + MLE-STAR Ablation)"]
    FEEDBACK -. "Single-Writer Ledger (AUDIT_TRAIL.json)" .-> RADAR["CeilingMonitor (Delta-MDE · Cross-Family Corr · kNN BER · E-Process)"]
    RADAR -- "GREEN / AMBER" --> L3
    RADAR -- "RED: Ceiling Reached" --> FREEZE["freeze (Merkle SHA-256 · CONTRACT.json · DECISION_BRIEF.md)"]
    FREEZE --> CONFIRM["confirm (1x Irreversible Single-Reveal Lock-Box · Romano-Wolf Max-T)"]
```

Every trial across `L1`, `L2`, and `L3` — including `--fast-screen-folds` rejects and component ablations — is recorded 1:1 in a **single-writer SQLite + `AUDIT_TRAIL.json` ledger physically outside agent write reach**, making score-file tampering (`CORAL #288`) structurally impossible.

---

## Progressive Freedom Ladder (`L1 → L2 → L3`)

Clinical studies need **speed and parsimony on day 1**, and **deep architectural freedom in week 4**. `Hodos` unlocks capability in three audited tiers with an **Escalating Epistemic Toll**:

| Tier | Execution Scope | Hardware & Stack | Complexity & Overfit Gate | Purpose |
|---|---|---|---|---|
| **`L1` Fast Floor** | Single-file tabular / 3D slice-bag MIL (`hodos run`) | Pure CPU (`numpy`, `scipy`, `scikit-learn`, zero heavy deps) | Harrell / Riley exact EPV floor ($E/p \ge 5$) + calibration check + modality cost-benefit | Establish an honest clinical anchor & modality value map in minutes |
| **`L2` Deep Modeling** | Single-workspace PyTorch MIL / Siamese-Delta / `volume_ref` (`TorchMILWorker`) | Native **Apple Silicon MPS**, **Windows CUDA**, or Linux CUDA (optional `hodos[deep]`) | **3-in-1 Neural Gate**: frozen-vs-trainable param audit + Train-vs-OOF Overfit Gap Gate + Calibration Gate + **Epistemic Toll over `L1`** | Unlock GPU representations, MONAI 3D transforms & PEFT/LoRA without false EPV kills |
| **`L3` Deep Grinding** | Multi-file `git worktree` lanes (`hodos grind` + `hodos check-local`) | Pluggable 30-line `SandboxProvider` (**Native** for Mac MPS / Win CUDA + **Docker GPU** `--network=none --read-only --gpus`) | Detached-commit grading + immutable `hodos_entry.py` SHA-256 + full-tree AST guard + **MLE-STAR ablation** + **Blum-Hardt Ladder** + **`CeilingMonitor`** | Match `CORAL`-class engineering freedom while preventing score tampering and validation erosion |

---

## How Hodos Compares

| Capability | Naive CV Scripts | Generic AutoML | Open Agentic Search (`CORAL` / `MLE-STAR`) | **`Hodos v1.0`** |
|---|---:|---:|---:|---:|
| **Irreversible single-reveal confirmation + Merkle code verify** | Manual | No | No | **Built-in** |
| **Single-writer tamper-proof ledger (immune to `CORAL #288`)** | N/A | Local | Writable agent state | **Built-in** |
| **Zero-budget synthetic preflight (`hodos check-local`)** | Manual | N/A | Burns real evals | **Built-in (0 budget)** |
| **1:1 transparent trial ledger ($M$) for PROBAST+AI / TRIPOD+AI** | Rare | Partial | Scattered | **Native `AUDIT_TRAIL.json`** |
| **Anti-erosion feedback (Blum-Hardt Ladder + MLE-STAR ablation)** | Full decimals | Full decimals | Full decimals (9–13% gap) | **Built-in** |
| **Data-ceiling radar & anytime-valid stopping (`CeilingMonitor`)** | Guesswork | Wall-clock | Endless hill-climbing | **Built-in (3-state light)** |
| **Cross-platform GPU (Mac MPS + Windows CUDA + Linux Docker)** | Manual | Partial | `srt` breaks on Windows | **Unified `SandboxProvider`** |

---

## Scientific Backing & Five Runtime Defense Layers

> **Dedicated Literature Sub-Research**: [`research/2026-12-16_validation_erosion_and_epistemic_defense/`](./research/2026-12-16_validation_erosion_and_epistemic_defense/README.md) — **22 primary source entries (28 verified BibTeX references)** ([`literature_matrix.md`](./research/2026-12-16_validation_erosion_and_epistemic_defense/literature_matrix.md), [`mechanisms_and_hodos_mapping.md`](./research/2026-12-16_validation_erosion_and_epistemic_defense/mechanisms_and_hodos_mapping.md), [`bibliography.bib`](./research/2026-12-16_validation_erosion_and_epistemic_defense/bibliography.bib)).

`Hodos` compiles **TRIPOD+AI (2024)** (*BMJ* `10.1136/bmj-2023-078378`), **CLAIM (2024)** (*Radiology: AI* `10.1148/ryai.240300`), **PROBAST+AI (2025)** (*BMJ* `10.1136/bmj-2024-082505`), and **FDA GMLP Principle 4** into executable code rather than honor-system checklists:

| Defense Layer | Peer-Reviewed Foundation | Concrete `Hodos` Runtime Enforcement |
|---|---|---|
| **1. Physical Lock-Box & Single-Reveal Firewall** | FDA GMLP Principle 4, PROBAST+AI (2025), Romano & Wolf (*JASA* 2005) | `hodos confirm` verifies Merkle code-tree SHA-256 against both `CONTRACT.json` and `frontier.sqlite`, writes irreversible consumption receipts *before* reading locked labels, and computes Studentized Romano-Wolf Max-$T$ cluster-adjusted p-values. |
| **2. Patient-Level Nested Isolation & Tamper Immunity** | Varma & Simon (*BMC Bioinf.* 2006), Cawley & Talbot (*JMLR* 2010), CLAIM (2024) | Subject-grouped outer/inner folds, label-blind bundles, read-only fold-scoped `load_volume`, 8 anti-cheat probes (AST allowlist banning network & `torch.load(..., weights_only=False)`, replay determinism, batch invariance, modality ablation), and a single-writer Control Plane. |
| **3. Tiered Capacity, Overfit & Calibration Gates** | Riley et al. (*BMJ* 2020), Van Calster et al. (*BMC Med.* 2019), Feng et al. (*Biometrics* 2021) | `L1` exact EPV floor; `L2`/`L3` frozen-vs-trainable separation + **Train-vs-OOF Overfit Gap Gate** + Calibration Slope Gate + **Escalating Epistemic Toll** over `L1`. |
| **4. Anti-Erosion Quantized Feedback & 1:1 Accounting** | Dwork et al. (*Science* 2015), Blum & Hardt (*ICML* 2015), Gossmann (*SIAM* 2021), MLE-STAR (*NeurIPS* 2025) | Zero-budget `check-local` preflight during debugging; every real evaluation (including `--fast-screen-folds` rejects) logged in `AUDIT_TRAIL.json`; agents receive **Ladder tiers + component ablations** instead of 6-decimal validation scalars. |
| **5. Data Ceiling Radar & Anytime-Valid Stop Meter** | Nadeau & Bengio (*MLJ* 2003), Renggli et al. (*NeurIPS* 2021 FeeBee), Ramdas (*Stat. Sci.* 2023), Grünwald (*JRSS-B* 2024) | `CeilingMonitor` combines 80%-power $\Delta_{\text{MDE}}$, cross-family OOF Spearman convergence & ensemble residual gain, subject-grouped $k$NN BER floor, and an anytime-valid futility e-process (`GREEN` / `AMBER` / `RED`). |

---

## End-to-End Lifecycle (7 Commands)

```bash
# 1. Initialize workspace & verify Discovery vs Locked Confirmation hash / subject-group / volume_ref interlock
hodos init --spec search_spec.yaml --workdir ./runs/my_study

# 2. Self-audit all 8 anti-cheat, AST, DoF-smuggling, weights_only & env-scrubbing probes
hodos redteam --workdir ./runs/my_study

# 3. Early Stage (L1 fast floor & modality value discovery on CPU)
hodos run --workdir ./runs/my_study --worker template --max-evals 16

# 4. Inspect frontier + Two-Track Pareto Champions + CeilingMonitor traffic light
hodos tree --workdir ./runs/my_study

# 5. Late-Stage Deep Grinding (0-budget synthetic preflight -> L3 multi-file git worktree sprints)
hodos check-local --workdir ./runs/my_study --lane lane_repr
hodos grind --workdir ./runs/my_study --lanes 2 --sprints 1 --sprint-budget 3 --worker builtin --sandbox auto

# 6. Pre-Confirmation Freeze (exports CONTRACT.json, DECISION_BRIEF.md, AUDIT_TRAIL.json & Merkle code bundle)
hodos freeze --workdir ./runs/my_study --node <selected_node_id> --out ./containers/frozen_candidate

# 7. Single-Reveal Locked Confirmation (executes ONCE; writes irreversible receipt before touching locked labels)
hodos confirm --workdir ./runs/my_study --container ./containers/frozen_candidate --n-boot 2000
```

> Running straight from a repo checkout or `dsh` plugin install without `pip install`? Substitute `python3 skills/hodos/scripts/hodos_run.py` for `hodos` — zero `PYTHONPATH` required.

---

## What Hodos Will NOT Do

Clear boundaries matter more than inflated claims:

- **It will not rescue zero-signal cohorts.** If your clinical features or imaging contain no predictive signal above noise, `CeilingMonitor` will turn `RED` early and tell you to collect better data or modalities rather than overfitting the validation split.
- **It will not unlock your confirmation test set twice.** Once `hodos confirm` writes its irreversible consumption receipt, re-running confirmation on the same locked pool is permanently blocked by design.
- **It does not replace independent external multi-center validation.** `Hodos` enforces internal discovery hygiene and single-reveal confirmation; clinical deployment still requires prospective or external-site evaluation aligned with TRIPOD+AI and local regulatory pathways.

---

## Research Dossiers & Ecosystem

- [`research/2026-12-16_validation_erosion_and_epistemic_defense/`](./research/2026-12-16_validation_erosion_and_epistemic_defense/README.md) — 22-paper primary literature backup + manuscript-ready `bibliography.bib` on clinical validation erosion, FDA test-data reuse, and PROBAST+AI / TRIPOD+AI compliance.
- [`research/2026-12-16_deep_grind_architecture/evidence_dossier.md`](./research/2026-12-16_deep_grind_architecture/evidence_dossier.md) — First-hand architecture evidence dossier comparing `MONAI 1.6.2`, `nnU-Net v2`, `CORAL v0.7.21`, `MLE-STAR`, `AIRA-Dojo`, `TorchMIL`, and GPU sandboxing.

Part of the **`iridyne`** Classical Greek epistemic tooling series:
- **`Akribeia`** (ἀκρίβεια) — Meta-harness empirical science, control descent, and comprehension-preserving autonomy
- **`Hodos`** (ὁδός) — Progressive multimodal discovery, late-stage deep grinding, data-ceiling monitoring, and single-reveal confirmation
- **`Kanon`** (κανών) — Companion methodological standards and publication governance (interoperates automatically when installed; not required to run `Hodos`)

---

## Citation

If `Hodos` or its validation-erosion literature dossier supports your clinical AI study or paper, you can cite it as:

```bibtex
@software{hodos2026,
  title   = {Hodos: Evidence-Gated Multimodal Discovery, Progressive L1--L3 Deep Grinding, and Single-Reveal Confirmation for Clinical Prediction},
  author  = {{Hodos Contributors}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/iridyne/hodos},
  license = {Apache-2.0}
}
```

---

## Contributing & License

Issues, bug reports, new clinical recipes (`L2`/`L3`), and PRs are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md) and [CHANGELOG.md](./CHANGELOG.md). Run the standalone test suite before opening a PR:

```bash
PYTHONPATH=src pytest tests/ -q
```

Licensed under the [Apache License 2.0](./LICENSE).

<details>
<summary>Star History</summary>
<p align="center">
  <a href="https://star-history.com/#iridyne/hodos&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date" />
    </picture>
  </a>
</p>
</details>
