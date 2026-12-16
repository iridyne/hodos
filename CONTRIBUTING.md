# Contributing to Hodos

Thank you for your interest in contributing to **Hodos**. We welcome bug reports, new clinical modeling recipes (`L2`/`L3`), multimodal benchmarks, literature additions, and documentation improvements.

## Core Design Principles

Every contribution must preserve Hodos's five epistemic guardrails:

1. **Zero core heavy dependencies**: Core `L1` discovery, `redteam`, `CeilingMonitor`, `freeze`, and `confirm` must run with only `numpy`, `scipy`, `scikit-learn`, and `pyyaml`. Keep `torch`, `monai`, `peft`, `timm`, and `nibabel` strictly lazy-imported under the optional `[deep]` extra.
2. **Single-writer Control Plane**: Candidate workers and agent lanes must never gain write access to grading ledgers, `frontier.sqlite`, or locked confirmation files.
3. **1:1 transparent trial accounting**: Every real evaluation on Discovery data (including fast-screen rejects and ablations) must be logged in `AUDIT_TRAIL.json`.
4. **Irreversible single-reveal confirmation**: Never weaken hash verification, Merkle code-tree validation, or pre-read lock-box consumption receipts in `hodos confirm`.
5. **Reproducible tests**: Add targeted unit or regression tests for every bug fix or new feature.

## Local Development Setup

```bash
git clone https://github.com/iridyne/hodos.git
cd hodos
pip install -e ".[dev]"

# Optional: install deep-grinding extras for L2/L3 tests
pip install -e ".[deep]"
```

Run the full standalone test suite before opening a PR:

```bash
pytest tests/ -q
```

Verify the `dsh-hodos` plugin and zero-`PYTHONPATH` launcher if you touch `dsh-plugin.js`, `package.json`, or `skills/hodos/`:

```bash
node --input-type=module -e 'import * as p from "./dsh-plugin.js"; let r; p.apply({skills:{registerProvider(f){r=f()}}}); console.log((await r.list())[0].name)'
(cd /tmp && env -u PYTHONPATH python3 /path/to/hodos/skills/hodos/scripts/hodos_run.py --help)
npm pack --dry-run
```

## AI-Assisted Contributions

AI-assisted code, test scaffolding, and documentation are welcome provided that:
- A human contributor has reviewed, executed, and verified all changes locally.
- Your PR description briefly discloses any AI assistance used (consistent with JOSS and open-science transparency norms).

## Good Areas to Contribute

- Additional clean-room `L2`/`L3` recipes in `src/hodos/workers/medical_recipes.py` (e.g., tabular-imaging alignment losses, survival calibration heads).
- Public, de-identified clinical benchmark notebooks in `examples/`.
- Cross-platform verification reports (Apple Silicon MPS, Windows CUDA, Linux Docker GPU).
- Additions to `research/2026-12-16_validation_erosion_and_epistemic_defense/` with verified peer-reviewed DOIs.
