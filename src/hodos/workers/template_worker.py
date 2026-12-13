"""Deterministic zero-LLM template worker generating clean, leak-free multimodal candidates.

Supports any subset of modalities x backbones (l2_logistic, elastic_net, hist_gbdt, extra_trees)
x fusion heads (none, equal_late, stacked_logit, conditional_residual_anchor, modality_dropout_gate)
x missingness policies (fold_median_plus_mask, modality_dropout).
"""

from __future__ import annotations

from pathlib import Path

from hodos.workers.base import CandidateArtifact, NodeBrief


def _backbone_code(backbone_family: str) -> tuple[str, str]:
    if backbone_family == "l2_logistic":
        imp = "from sklearn.linear_model import LogisticRegressionCV"
        builder = (
            "def _build_estimator(seed: int):\n"
            "    return LogisticRegressionCV(\n"
            "        Cs=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],\n"
            "        cv=3, scoring='neg_log_loss', max_iter=500, random_state=seed\n"
            "    )\n"
        )
        return imp, builder
    if backbone_family == "elastic_net":
        imp = "from sklearn.linear_model import LogisticRegression"
        builder = (
            "def _build_estimator(seed: int):\n"
            "    return LogisticRegression(\n"
            "        penalty='elasticnet', solver='saga', l1_ratio=0.35, C=0.25,\n"
            "        max_iter=800, random_state=seed\n"
            "    )\n"
        )
        return imp, builder
    if backbone_family == "hist_gbdt":
        imp = "from sklearn.ensemble import HistGradientBoostingClassifier"
        builder = (
            "def _build_estimator(seed: int):\n"
            "    return HistGradientBoostingClassifier(\n"
            "        max_depth=3, max_leaf_nodes=12, min_samples_leaf=25,\n"
            "        l2_regularization=5.0, learning_rate=0.05, max_iter=120, random_state=seed\n"
            "    )\n"
        )
        return imp, builder
    if backbone_family == "extra_trees":
        imp = "from sklearn.ensemble import ExtraTreesClassifier"
        builder = (
            "def _build_estimator(seed: int):\n"
            "    return ExtraTreesClassifier(\n"
            "        n_estimators=160, max_depth=5, min_samples_leaf=15,\n"
            "        max_features='sqrt', random_state=seed\n"
            "    )\n"
        )
        return imp, builder
    raise ValueError(f"Unsupported template backbone_family: {backbone_family}")


def _fusion_code(fusion_head: str, anchor_modality: str, missingness_policy: str) -> str:
    dropout_block = ""
    if missingness_policy == "modality_dropout":
        dropout_block = (
            "    # Modality-dropout augmentation on training copies to improve cross-site MNAR robustness\n"
            "    rng_drop = np.random.default_rng(seed + 313)\n"
        )

    if fusion_head == "none":
        return (
            "def fit(train_bundle: dict, seed: int) -> dict:\n"
            "    y = np.asarray(train_bundle['y'], dtype=np.int64)\n"
            "    preps, mats = {}, []\n"
            "    for m in MODALITIES:\n"
            "        prep, Xm = _fit_preprocess(train_bundle[f'X_{m}'])\n"
            "        preps[m] = prep\n"
            "        mats.append(Xm)\n"
            "    X_all = np.hstack(mats)\n"
            "    est = _build_estimator(seed)\n"
            "    est.fit(X_all, y)\n"
            "    return {\n"
            "        'preps': preps, 'est': est,\n"
            "        'trainable_parameter_count': _count_params(X_all.shape[1]),\n"
            "    }\n\n"
            "def predict_proba(model: dict, valid_bundle: dict) -> np.ndarray:\n"
            "    mats = [_apply_preprocess(model['preps'][m], valid_bundle[f'X_{m}']) for m in MODALITIES]\n"
            "    X_all = np.hstack(mats)\n"
            "    return np.clip(model['est'].predict_proba(X_all)[:, 1], 1e-6, 1.0 - 1e-6)\n"
        )

    if fusion_head == "equal_late":
        return (
            "def fit(train_bundle: dict, seed: int) -> dict:\n"
            "    y = np.asarray(train_bundle['y'], dtype=np.int64)\n"
            "    preps, ests, total_p = {}, {}, 0\n"
            "    for i, m in enumerate(MODALITIES):\n"
            "        prep, Xm = _fit_preprocess(train_bundle[f'X_{m}'])\n"
            "        est = _build_estimator(seed + i * 17)\n"
            "        est.fit(Xm, y)\n"
            "        preps[m], ests[m] = prep, est\n"
            "        total_p += _count_params(Xm.shape[1])\n"
            "    return {'preps': preps, 'ests': ests, 'trainable_parameter_count': total_p}\n\n"
            "def predict_proba(model: dict, valid_bundle: dict) -> np.ndarray:\n"
            "    logits = []\n"
            "    for m in MODALITIES:\n"
            "        Xm = _apply_preprocess(model['preps'][m], valid_bundle[f'X_{m}'])\n"
            "        pm = np.clip(model['ests'][m].predict_proba(Xm)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "        logits.append(np.log(pm / (1.0 - pm)))\n"
            "    avg_logit = np.mean(np.vstack(logits), axis=0)\n"
            "    return 1.0 / (1.0 + np.exp(-np.clip(avg_logit, -15.0, 15.0)))\n"
        )

    if fusion_head == "stacked_logit":
        return (
            "from sklearn.model_selection import StratifiedKFold\n"
            "from sklearn.linear_model import LogisticRegression\n\n"
            "def fit(train_bundle: dict, seed: int) -> dict:\n"
            "    y = np.asarray(train_bundle['y'], dtype=np.int64)\n"
            "    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)\n"
            "    oof_logits = np.zeros((len(y), len(MODALITIES)), dtype=np.float64)\n"
            "    preps, ests, total_p = {}, {}, 0\n"
            "    for j, m in enumerate(MODALITIES):\n"
            "        X_raw = train_bundle[f'X_{m}']\n"
            "        for tr, va in skf.split(X_raw, y):\n"
            "            p_in, Xtr = _fit_preprocess(X_raw[tr])\n"
            "            Xva = _apply_preprocess(p_in, X_raw[va])\n"
            "            e_in = _build_estimator(seed + j * 13)\n"
            "            e_in.fit(Xtr, y[tr])\n"
            "            pv = np.clip(e_in.predict_proba(Xva)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "            oof_logits[va, j] = np.log(pv / (1.0 - pv))\n"
            "        prep, Xm = _fit_preprocess(X_raw)\n"
            "        est = _build_estimator(seed + j * 17)\n"
            "        est.fit(Xm, y)\n"
            "        preps[m], ests[m] = prep, est\n"
            "        total_p += _count_params(Xm.shape[1])\n"
            "    meta = LogisticRegression(C=0.5, max_iter=400, random_state=seed)\n"
            "    meta.fit(oof_logits, y)\n"
            "    return {'preps': preps, 'ests': ests, 'meta': meta, 'trainable_parameter_count': total_p + len(MODALITIES)}\n\n"
            "def predict_proba(model: dict, valid_bundle: dict) -> np.ndarray:\n"
            "    cols = []\n"
            "    for m in MODALITIES:\n"
            "        Xm = _apply_preprocess(model['preps'][m], valid_bundle[f'X_{m}'])\n"
            "        pm = np.clip(model['ests'][m].predict_proba(Xm)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "        cols.append(np.log(pm / (1.0 - pm)))\n"
            "    Z = np.column_stack(cols)\n"
            "    return np.clip(model['meta'].predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)\n"
        )

    if fusion_head == "conditional_residual_anchor":
        return (
            "from sklearn.model_selection import StratifiedKFold\n"
            "from sklearn.linear_model import Ridge, LogisticRegression\n\n"
            f"ANCHOR_MOD = {anchor_modality!r}\n\n"
            "def fit(train_bundle: dict, seed: int) -> dict:\n"
            "    y = np.asarray(train_bundle['y'], dtype=np.int64)\n"
            "    anchor = ANCHOR_MOD if ANCHOR_MOD in MODALITIES else MODALITIES[0]\n"
            "    sec_mods = [m for m in MODALITIES if m != anchor]\n"
            "    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)\n"
            "    X_anc_raw = train_bundle[f'X_{anchor}']\n"
            "    anc_oof_p = np.zeros(len(y), dtype=np.float64)\n"
            "    for tr, va in skf.split(X_anc_raw, y):\n"
            "        p_in, Xtr = _fit_preprocess(X_anc_raw[tr])\n"
            "        Xva = _apply_preprocess(p_in, X_anc_raw[va])\n"
            "        e_in = _build_estimator(seed)\n"
            "        e_in.fit(Xtr, y[tr])\n"
            "        anc_oof_p[va] = np.clip(e_in.predict_proba(Xva)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "    anc_oof_logit = np.log(anc_oof_p / (1.0 - anc_oof_p))\n"
            "    # Residuals: secondary modalities must correct anchor errors, not duplicate anchor!\n"
            "    residual_target = y.astype(np.float64) - anc_oof_p\n"
            "    prep_anc, X_anc = _fit_preprocess(X_anc_raw)\n"
            "    est_anc = _build_estimator(seed)\n"
            "    est_anc.fit(X_anc, y)\n"
            "    sec_preps, sec_models, sec_oof_deltas = {}, {}, []\n"
            "    total_p = _count_params(X_anc.shape[1])\n"
            "    for j, m in enumerate(sec_mods):\n"
            "        Xm_raw = train_bundle[f'X_{m}']\n"
            "        oof_r = np.zeros(len(y), dtype=np.float64)\n"
            "        for tr, va in skf.split(Xm_raw, y):\n"
            "            pm_in, Xmtr = _fit_preprocess(Xm_raw[tr])\n"
            "            Xmva = _apply_preprocess(pm_in, Xm_raw[va])\n"
            "            rm_in = Ridge(alpha=25.0)\n"
            "            rm_in.fit(Xmtr, residual_target[tr])\n"
            "            oof_r[va] = rm_in.predict(Xmva)\n"
            "        pm_full, Xm_full = _fit_preprocess(Xm_raw)\n"
            "        rm_full = Ridge(alpha=25.0)\n"
            "        rm_full.fit(Xm_full, residual_target)\n"
            "        sec_preps[m], sec_models[m] = pm_full, rm_full\n"
            "        sec_oof_deltas.append(oof_r)\n"
            "        total_p += max(2, Xm_full.shape[1] // 2)\n"
            "    cal_X = np.column_stack([anc_oof_logit] + sec_oof_deltas)\n"
            "    cal = LogisticRegression(C=0.5, max_iter=400, random_state=seed)\n"
            "    cal.fit(cal_X, y)\n"
            "    return {\n"
            "        'anchor': anchor, 'sec_mods': sec_mods,\n"
            "        'prep_anc': prep_anc, 'est_anc': est_anc,\n"
            "        'sec_preps': sec_preps, 'sec_models': sec_models,\n"
            "        'cal': cal, 'trainable_parameter_count': total_p + len(sec_mods) + 1,\n"
            "    }\n\n"
            "def predict_proba(model: dict, valid_bundle: dict) -> np.ndarray:\n"
            "    X_anc = _apply_preprocess(model['prep_anc'], valid_bundle[f\"X_{model['anchor']}\"])\n"
            "    p_anc = np.clip(model['est_anc'].predict_proba(X_anc)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "    anc_logit = np.log(p_anc / (1.0 - p_anc))\n"
            "    deltas = [\n"
            "        model['sec_models'][m].predict(_apply_preprocess(model['sec_preps'][m], valid_bundle[f'X_{m}']))\n"
            "        for m in model['sec_mods']\n"
            "    ]\n"
            "    cal_X = np.column_stack([anc_logit] + deltas)\n"
            "    return np.clip(model['cal'].predict_proba(cal_X)[:, 1], 1e-6, 1.0 - 1e-6)\n"
        )

    if fusion_head == "modality_dropout_gate":
        return (
            "from sklearn.model_selection import StratifiedKFold\n"
            "from sklearn.linear_model import LogisticRegression\n\n"
            "def fit(train_bundle: dict, seed: int) -> dict:\n"
            "    y = np.asarray(train_bundle['y'], dtype=np.int64)\n"
            "    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)\n"
            "    oof_logits = np.zeros((len(y), len(MODALITIES)), dtype=np.float64)\n"
            "    preps, ests, total_p = {}, {}, 0\n"
            "    for j, m in enumerate(MODALITIES):\n"
            "        X_raw = train_bundle[f'X_{m}']\n"
            "        for tr, va in skf.split(X_raw, y):\n"
            "            p_in, Xtr = _fit_preprocess(X_raw[tr])\n"
            "            Xva = _apply_preprocess(p_in, X_raw[va])\n"
            "            e_in = _build_estimator(seed + j * 19)\n"
            "            e_in.fit(Xtr, y[tr])\n"
            "            pv = np.clip(e_in.predict_proba(Xva)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "            oof_logits[va, j] = np.log(pv / (1.0 - pv))\n"
            "        prep, Xm = _fit_preprocess(X_raw)\n"
            "        est = _build_estimator(seed + j * 23)\n"
            "        est.fit(Xm, y)\n"
            "        preps[m], ests[m] = prep, est\n"
            "        total_p += _count_params(Xm.shape[1])\n"
            "    # Synthetic modality-dropout augmentation on meta-gate for cross-site MNAR robustness\n"
            "    rng = np.random.default_rng(seed + 701)\n"
            "    aug_Z, aug_y = [oof_logits], [y]\n"
            "    for _ in range(2):\n"
            "        mask = rng.uniform(0.0, 1.0, size=oof_logits.shape) > 0.20\n"
            "        # Keep at least one modality active per row\n"
            "        empty = ~mask.any(axis=1)\n"
            "        mask[empty, 0] = True\n"
            "        aug_Z.append(oof_logits * mask.astype(np.float64))\n"
            "        aug_y.append(y)\n"
            "    meta = LogisticRegression(C=0.3, max_iter=400, random_state=seed)\n"
            "    meta.fit(np.vstack(aug_Z), np.concatenate(aug_y))\n"
            "    return {'preps': preps, 'ests': ests, 'meta': meta, 'trainable_parameter_count': total_p + len(MODALITIES)}\n\n"
            "def predict_proba(model: dict, valid_bundle: dict) -> np.ndarray:\n"
            "    cols = []\n"
            "    for m in MODALITIES:\n"
            "        X_raw = valid_bundle[f'X_{m}']\n"
            "        avail = (~np.isnan(X_raw)).any(axis=1).astype(np.float64)\n"
            "        Xm = _apply_preprocess(model['preps'][m], X_raw)\n"
            "        pm = np.clip(model['ests'][m].predict_proba(Xm)[:, 1], 1e-5, 1.0 - 1e-5)\n"
            "        cols.append(np.log(pm / (1.0 - pm)) * avail)\n"
            "    Z = np.column_stack(cols)\n"
            "    return np.clip(model['meta'].predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)\n"
        )

    raise ValueError(f"Unsupported fusion_head: {fusion_head}")


class DeterministicTemplateWorker:
    """Zero-LLM deterministic worker composing verified components from Hodos catalog."""

    name = "template"

    def propose(self, brief: NodeBrief, out_dir: Path) -> CandidateArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        imp_line, builder_code = _backbone_code(brief.backbone_family)
        fusion_block = _fusion_code(brief.fusion_head, brief.anchor_modality, brief.missingness_policy)

        # Conservative degrees-of-freedom proxy for EPV check
        if brief.backbone_family in {"hist_gbdt", "extra_trees"}:
            param_fn = "def _count_params(n_features: int) -> int:\n    return max(4, int(n_features * 1.5))\n"
        else:
            param_fn = "def _count_params(n_features: int) -> int:\n    return max(2, int(n_features) + 1)\n"

        # Strict train-only median + std preprocessing (100% validation batch invariant!)
        if brief.missingness_policy == "modality_dropout":
            prep_block = (
                "def _fit_preprocess(X_raw: np.ndarray) -> tuple[dict, np.ndarray]:\n"
                "    X = np.asarray(X_raw, dtype=np.float64)\n"
                "    med = np.nanmedian(X, axis=0)\n"
                "    med = np.where(np.isfinite(med), med, 0.0)\n"
                "    miss_rate = np.mean(np.isnan(X), axis=0)\n"
                "    keep_mask_cols = np.flatnonzero((miss_rate > 0.02) & (miss_rate < 0.98))\n"
                "    X_imp = np.where(np.isnan(X), med, X)\n"
                "    mu = np.mean(X_imp, axis=0)\n"
                "    sd = np.std(X_imp, axis=0)\n"
                "    sd = np.where(sd > 1e-8, sd, 1.0)\n"
                "    Xs = np.clip((X_imp - mu) / sd, -6.0, 6.0)\n"
                "    if len(keep_mask_cols) > 0:\n"
                "        M = np.isnan(X[:, keep_mask_cols]).astype(np.float64)\n"
                "        Xs = np.hstack([Xs, M])\n"
                "    return {'med': med, 'mu': mu, 'sd': sd, 'mask_cols': keep_mask_cols}, Xs\n\n"
                "def _apply_preprocess(prep: dict, X_raw: np.ndarray) -> np.ndarray:\n"
                "    X = np.asarray(X_raw, dtype=np.float64)\n"
                "    X_imp = np.where(np.isnan(X), prep['med'], X)\n"
                "    Xs = np.clip((X_imp - prep['mu']) / prep['sd'], -6.0, 6.0)\n"
                "    if len(prep['mask_cols']) > 0:\n"
                "        M = np.isnan(X[:, prep['mask_cols']]).astype(np.float64)\n"
                "        Xs = np.hstack([Xs, M])\n"
                "    return Xs\n"
            )
        else:
            prep_block = (
                "def _fit_preprocess(X_raw: np.ndarray) -> tuple[dict, np.ndarray]:\n"
                "    X = np.asarray(X_raw, dtype=np.float64)\n"
                "    med = np.nanmedian(X, axis=0)\n"
                "    med = np.where(np.isfinite(med), med, 0.0)\n"
                "    X_imp = np.where(np.isnan(X), med, X)\n"
                "    mu = np.mean(X_imp, axis=0)\n"
                "    sd = np.std(X_imp, axis=0)\n"
                "    sd = np.where(sd > 1e-8, sd, 1.0)\n"
                "    Xs = np.clip((X_imp - mu) / sd, -6.0, 6.0)\n"
                "    return {'med': med, 'mu': mu, 'sd': sd}, Xs\n\n"
                "def _apply_preprocess(prep: dict, X_raw: np.ndarray) -> np.ndarray:\n"
                "    X = np.asarray(X_raw, dtype=np.float64)\n"
                "    X_imp = np.where(np.isnan(X), prep['med'], X)\n"
                "    return np.clip((X_imp - prep['mu']) / prep['sd'], -6.0, 6.0)\n"
            )

        code = (
            f'"""Auto-generated Hodos candidate: {brief.node_id}."""\n\n'
            "from __future__ import annotations\n\n"
            "import numpy as np\n"
            f"{imp_line}\n\n"
            f"MODALITIES = {sorted(brief.modalities)!r}\n\n"
            "def get_spec() -> dict:\n"
            "    return {\n"
            f"        'node_id': {brief.node_id!r},\n"
            f"        'modalities': MODALITIES,\n"
            f"        'temporal_policy': {brief.temporal_policy!r},\n"
            f"        'backbone_family': {brief.backbone_family!r},\n"
            f"        'fusion_head': {brief.fusion_head!r},\n"
            f"        'missingness_policy': {brief.missingness_policy!r},\n"
            "    }\n\n"
            f"{param_fn}\n"
            f"{prep_block}\n"
            f"{builder_code}\n"
            f"{fusion_block}"
        )

        cand_path = out_dir / "candidate.py"
        cand_path.write_text(code, encoding="utf-8")
        return CandidateArtifact(
            candidate_path=cand_path,
            source_code=code,
            worker_name=self.name,
            notes=f"{brief.backbone_family}+{brief.fusion_head} on {sorted(brief.modalities)}",
        )
