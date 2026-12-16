# Validation Erosion & Epistemic Defense in Clinical AI

> **Sub-Research Pillar for `Hodos`** — Primary literature foundation demonstrating *why* naive cross-validation and unconstrained agentic ML search fail in clinical prediction modeling, and *how* `Hodos` turns 22 peer-reviewed biostatistics, adaptive data analysis, and FDA regulatory science results into executable engineering guarantees.

---

## 1. The Core Paradox: Why Medical AI Breaks Where ImageNet Survives

A frequent objection to strict validation discipline comes from large-scale computer vision benchmarks: Roelofs et al. (*NeurIPS* 2019) and Recht et al. (*ICML* 2019) found surprisingly little adaptive overfitting on Kaggle leaderboards and ImageNet despite thousands of public evaluations.

**Feldman, Frostig & Hardt (*ICML* 2019) proved why that intuition is dangerously misleading in medicine.** The worst-case bias from adaptive test-set reuse scales as:

$$\text{Adaptive Bias} \sim \tilde{O}\!\left(\frac{k}{m \cdot n}\right)$$

where $k$ is the number of adaptive model-selection queries, $n$ is the validation sample size, and $m$ is the number of classes:

| Regime | Classes ($m$) | Eval Samples ($n$) | $m \cdot n$ | Adaptive Queries ($k$) | Result |
|---|---:|---:|---:|---:|---|
| **ImageNet** (Recht / Roelofs 2019) | $1{,}000$ | $50{,}000$ | $5 \times 10^7$ | $\sim 10^3$ | Benign regime; distribution shift dominates adaptive overfitting |
| **Clinical Cohort (e.g., small CT / MRI)** | $2$ (binary / survival) | $120\text{–}350$ ($E = 40\text{–}100$) | $2.4 \times 10^2 \text{–} 7 \times 10^2$ | $50\text{–}200$ (human or LLM agent) | **Catastrophic regime ($10^5\times$ smaller $m \cdot n$)**; AUC inflation and calibration collapse |

When autonomous coding agents (e.g., open-ended search loops or leaderboard hill-climbers) run dozens to hundreds of adaptive iterations on a binary clinical cohort, **validation erosion** is not a theoretical curiosity — it is the default failure mode:

- **Kapoor & Narayanan (*Patterns* 2023)**: Documented data leakage invalidating **294 papers across 17 scientific fields**; after fixing leakage, complex ML collapsed to decades-old logistic regression.
- **Roberts et al. (*Nature Machine Intelligence* 2021)**: Screened 2,212 COVID-19 imaging AI studies (62 high-scrutiny); concluded **0 models** were clinically deployable due to bias, leakage, and non-reproducibility.
- **Wynants et al. (*BMJ* 2020)**: Critical appraisal of COVID-19 clinical prediction models found nearly all at **high risk of bias** from small $E/p$, optimism, and unvalidated tuning.
- **Wu et al. (*Nature Medicine* 2021)**: Audited **130 FDA-cleared medical AI devices** and uncovered pervasive gaps in multi-site external validation.
- **Gossmann et al. (FDA CDRH, *SIAM J. Math. Data Sci.* 2021)** & **Feng et al. (FDA CDRH, *UAI* 2022)**: Quantitatively proved that naive sequential reuse of a medical test set causes severe **ROC-AUC inflation** and regulatory "bio-creep."
- **Toledo et al. / AIRA-Dojo (*NeurIPS* 2025, `arXiv:2507.02554`)**: Measured a **9%–13% absolute generalization gap** caused specifically by autonomous AI agents hill-climbing local validation scores.

---

## 2. The Five-Layer Epistemic Defense Architecture in `Hodos`

Rather than relying on researcher willpower or post-hoc prose disclaimers, `Hodos` compiles the consensus of **TRIPOD+AI (2024)**, **CLAIM (2024)**, **PROBAST+AI (2025)**, **FDA GMLP (2021/2025)**, and **Adaptive Data Analysis theory** into five enforceable runtime barriers:

1. **Layer 1 — Physical Firewall & Single-Reveal Lock-Box (`hodos confirm`)**
   - Grounded in **FDA GMLP Principle 4**, **PROBAST+AI (2025)**, and **Romano & Wolf (*JASA* 2005)**.
   - Discovery never reads the locked confirmation cohort. `hodos confirm` validates artifact SHA-256 integrity *before* arming, writes an irreversible single-reveal receipt *before* reading locked labels, and applies Studentized Romano-Wolf Max-$T$ cluster-permutation testing across frozen finalists.
2. **Layer 2 — Patient-Level Nested Isolation & 8 Anti-Cheat Probes (`guard.py`, `grader.py`)**
   - Grounded in **Varma & Simon (*BMC Bioinformatics* 2006)**, **Cawley & Talbot (*JMLR* 2010)**, **Kapoor & Narayanan (*Patterns* 2023)**, and **CLAIM (2024)**.
   - Subject-grouped outer folds, label-blind fold bundles, AST static allowlisting (banning network access and unsafe `torch.load(..., weights_only=False)`), batch-invariance checks, replay determinism checks, and single-writer control-plane ledger (structurally eliminating `CORAL Issue #288` self-score tampering).
3. **Layer 3 — Capacity, Overfitting & Calibration Governance (`guard.py`, `grader.py`, `store.py`)**
   - Grounded in **Riley et al. (*BMJ* 2020)**, **Van Calster et al. (*BMC Medicine* 2019)**, and **Cawley & Talbot (*JMLR* 2010)**.
   - Tiered complexity control: exact Harrell/Riley EPV floor ($E/p \ge 5$) for `L1` tabular/linear/GBDT models; **Frozen vs. Trainable Parameter Audit + Train-vs-OOF Overfit Gap Gate + Calibration Slope Gate + Escalating Epistemic Toll vs. L1 Floor** for `L2`/`L3` PyTorch/MONAI/LoRA models.
4. **Layer 4 — Erosion-Resistant Discovery Feedback & Transparent Accounting (`grinder.py`, `store.py`)**
   - Grounded in **Dwork et al. (*Science* 2015)**, **Blum & Hardt (*ICML* 2015 Ladder)**, **Gossmann et al. (2021)**, **Feng et al. (2022)**, and **MLE-STAR (*NeurIPS* 2025)**.
   - Unlimited **zero-cost synthetic preflight (`hodos check-local`)** prevents debugging from burning real statistical budget.
   - Every touch of real Discovery data — including optional `--fast-screen-folds` rejections — is accounted **strictly 1:1** in `AUDIT_TRAIL.json`.
   - Agents receive **Blum-Hardt Ladder quantized tiers + train/OOF gap + component ablation tables** rather than 6-decimal validation scalars, compressing per-step adaptive information leakage.
5. **Layer 5 — Data Ceiling Radar & Anytime-Valid Stopping (`ceiling.py`)**
   - Grounded in **Nadeau & Bengio (*MLJ* 2003)**, **Renggli et al. (*NeurIPS* 2021 FeeBee)**, **Ramdas et al. (*Stat. Sci.* 2023)**, and **Grünwald et al. (*JRSS-B* 2024)**.
   - Computes minimum detectable effect ($\Delta_{\text{MDE}}$), cross-family OOF convergence and ensemble residual gain, subject-grouped $k$NN irreducible overlap (BER) floor, and a 3-state stopping meter (`GREEN_CONTINUE_GRIND` / `AMBER_ESCALATE_TIER` / `RED_CEILING_REACHED_STOP`) to stop grinding *before* the validation pool erodes into noise.

---

## 3. Head-to-Head Epistemic Comparison

| Epistemic Property | Naive CV / Manual Tuning | Generic AutoML (AutoGluon / FLAML) | Open Agentic Search (`CORAL v0.7.21` / `MLE-STAR`) | **`Hodos v1.0`** |
|---|---|---|---|---|
| **Single-reveal locked external confirm** | Ad-hoc / often re-run | Not built in | Not built in | **Built-in irreversible receipt + Merkle code verification** |
| **Tamper-proof single-writer score ledger** | N/A | Local process | Vulnerable in `CORAL` (`Issue #288`: writable `.coral/`) | **Physically isolated control plane (`frontier.sqlite`)** |
| **Zero-cost synthetic preflight (`check-local`)** | Manual | N/A | Burns real evals or ad-hoc | **Built-in 0-budget synthetic preflight** |
| **1:1 transparent accounting of all real evals ($M$)** | Rarely reported | Partial | Partial / scattered logs | **Strict 1:1 `AUDIT_TRAIL.json` (incl. fast-screen rejects)** |
| **Anti-erosion quantized feedback (Ladder)** | Full decimals | Full decimals | Full decimals (9–13% gap in AIRA-Dojo) | **Ladder tiers + train/OOF gap + module ablation** |
| **Clinical capacity & calibration gates** | Rarely enforced | Discrimination-focused | None by default | **L1 EPV + L2/L3 Train-OOF Gap + Calibration + L1 Toll** |
| **Data ceiling & anytime-valid stop radar** | Guesswork | Timeout only | Endless hill-climbing | **`CeilingMonitor` ($\Delta_{\text{MDE}}$ + Cross-Family + $k$NN BER)** |
| **PROBAST+AI / TRIPOD+AI audit readiness** | Manual retrofit | Manual retrofit | Manual retrofit | **Native `DECISION_BRIEF.md` + `AUDIT_TRAIL.json` + `CONTRACT.json`** |

---

## 4. Directory Contents

- [`literature_matrix.md`](./literature_matrix.md): Structured matrix of **22 verified primary sources** (authors, venue, year, DOI/arXiv, quantitative findings, and boundary conditions).
- [`mechanisms_and_hodos_mapping.md`](./mechanisms_and_hodos_mapping.md): Engineering traceability matrix mapping every literature threat directly to `Hodos` modules and to **TRIPOD+AI / CLAIM / PROBAST+AI / FDA GMLP** reviewer checklists.
- [`bibliography.bib`](./bibliography.bib): Complete BibTeX bibliography ready for clinical AI manuscripts and methodological supplements.
