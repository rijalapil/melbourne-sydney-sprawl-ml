"""Step 4: 4-model Spatial Block CV vs. Random CV benchmark & uncertainty analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES


@dataclass
class ModelBenchmarkRow:
    model_name: str
    spatial_cv_accuracy: float
    spatial_cv_macro_f1: float
    spatial_cv_weighted_f1: float
    random_cv_macro_f1: float
    spatial_leakage_gap: float
    fit_predict_ms: float


@dataclass
class MLBenchmarkReport:
    best_model_name: str
    best_estimator: Any
    classes_present: list[int]
    class_names: list[str]
    rows: list[ModelBenchmarkRow]
    confusion_matrix: np.ndarray
    per_class_metrics: dict[str, dict[str, float]]
    permutation_importances: dict[str, float]
    spatial_cv_accuracy: float
    spatial_cv_macro_f1: float
    random_cv_macro_f1: float
    spatial_leakage_gap: float
    n_train_samples: int
    n_spatial_blocks: int
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))

    def comparison_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Model": r.model_name,
                    "Spatial-CV Accuracy": round(r.spatial_cv_accuracy * 100, 2),
                    "Spatial-CV Macro-F1": round(r.spatial_cv_macro_f1 * 100, 2),
                    "Spatial-CV Weighted-F1": round(r.spatial_cv_weighted_f1 * 100, 2),
                    "Random-CV Macro-F1": round(r.random_cv_macro_f1 * 100, 2),
                    "Leakage Gap (pp)": round(r.spatial_leakage_gap * 100, 2),
                    "CV Time (ms)": round(r.fit_predict_ms, 1),
                }
                for r in self.rows
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_model": self.best_model_name,
            "n_train_samples": self.n_train_samples,
            "n_spatial_blocks": self.n_spatial_blocks,
            "spatial_cv_accuracy": self.spatial_cv_accuracy,
            "spatial_cv_macro_f1": self.spatial_cv_macro_f1,
            "random_cv_macro_f1": self.random_cv_macro_f1,
            "spatial_leakage_gap": self.spatial_leakage_gap,
            "models": [
                {
                    "model_name": r.model_name,
                    "spatial_cv_accuracy": r.spatial_cv_accuracy,
                    "spatial_cv_macro_f1": r.spatial_cv_macro_f1,
                    "spatial_cv_weighted_f1": r.spatial_cv_weighted_f1,
                    "random_cv_macro_f1": r.random_cv_macro_f1,
                    "spatial_leakage_gap": r.spatial_leakage_gap,
                    "fit_predict_ms": r.fit_predict_ms,
                }
                for r in self.rows
            ],
            "per_class_metrics": self.per_class_metrics,
            "top_permutation_importances": dict(list(self.permutation_importances.items())[:10]),
        }


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=400, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=8,
            learning_rate=0.08,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        ),
        "MLPNeuralNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        max_iter=100,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _spatial_block_ids(height: int, width: int, grid_n: int = 4) -> np.ndarray:
    r_block = np.minimum((np.arange(height) * grid_n) // max(height, 1), grid_n - 1)
    c_block = np.minimum((np.arange(width) * grid_n) // max(width, 1), grid_n - 1)
    return (r_block[:, None] * grid_n + c_block[None, :]).astype(np.int32)


def run_landcover_benchmark(
    feats_t1: np.ndarray,
    anchors_t1: np.ndarray,
    feats_t2: np.ndarray,
    anchors_t2: np.ndarray,
    landcover_names: dict[int, str],
    max_per_class: int = 650,
    random_state: int = 42,
    run_all_models: bool = True,
) -> MLBenchmarkReport:
    rng = np.random.default_rng(random_state)
    h, w, n_feat = feats_t1.shape
    blocks = _spatial_block_ids(h, w, grid_n=4).ravel()

    x_all = np.vstack([feats_t1.reshape(-1, n_feat), feats_t2.reshape(-1, n_feat)])
    y_all = np.concatenate([anchors_t1.ravel(), anchors_t2.ravel()])
    g_all = np.concatenate([blocks, blocks])

    valid_idx = np.where(y_all >= 0)[0]
    if valid_idx.size < 60:
        raise RuntimeError("Insufficient high-confidence anchor pixels to train ML benchmark.")

    sampled_indices = []
    classes_present = sorted(int(c) for c in np.unique(y_all[valid_idx]))
    for cls in classes_present:
        cls_idx = valid_idx[y_all[valid_idx] == cls]
        take = min(len(cls_idx), max_per_class)
        sampled_indices.append(rng.choice(cls_idx, size=take, replace=False))
    sel = np.concatenate(sampled_indices)

    X = np.nan_to_num(x_all[sel], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = y_all[sel].astype(np.int32)
    groups = g_all[sel].astype(np.int32)

    unique_blocks = np.unique(groups)
    n_spatial_splits = min(4, len(unique_blocks))
    min_class_count = int(min(np.bincount(y)[classes_present]))
    n_rand_splits = min(4, max(2, min_class_count))

    candidates = build_candidate_models(random_state=random_state)
    if not run_all_models:
        candidates = {"RandomForest": candidates["RandomForest"]}

    rows: list[ModelBenchmarkRow] = []
    oof_preds_by_model: dict[str, np.ndarray] = {}

    gkf = GroupKFold(n_splits=max(2, n_spatial_splits))
    skf = StratifiedKFold(n_splits=n_rand_splits, shuffle=True, random_state=random_state)
    spatial_splits = list(gkf.split(X, y, groups=groups))
    first_spatial_split = spatial_splits[0]

    for model_name, est in candidates.items():
        t0 = time.perf_counter()

        oof_spatial = np.full_like(y, fill_value=-1)
        for tr_idx, va_idx in spatial_splits:
            if len(np.unique(y[tr_idx])) < 2:
                continue
            m = clone(est)
            m.fit(X[tr_idx], y[tr_idx])
            oof_spatial[va_idx] = m.predict(X[va_idx])

        valid_oof = oof_spatial >= 0
        sp_acc = float(accuracy_score(y[valid_oof], oof_spatial[valid_oof])) if np.any(valid_oof) else 0.0
        sp_f1 = float(f1_score(y[valid_oof], oof_spatial[valid_oof], average="macro", zero_division=0)) if np.any(valid_oof) else 0.0
        sp_wf1 = float(f1_score(y[valid_oof], oof_spatial[valid_oof], average="weighted", zero_division=0)) if np.any(valid_oof) else 0.0

        oof_rand = np.full_like(y, fill_value=-1)
        for tr_idx, va_idx in skf.split(X, y):
            m_r = clone(est)
            m_r.fit(X[tr_idx], y[tr_idx])
            oof_rand[va_idx] = m_r.predict(X[va_idx])
        valid_r = oof_rand >= 0
        rand_f1 = float(f1_score(y[valid_r], oof_rand[valid_r], average="macro", zero_division=0)) if np.any(valid_r) else sp_f1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            ModelBenchmarkRow(
                model_name=model_name,
                spatial_cv_accuracy=round(sp_acc, 4),
                spatial_cv_macro_f1=round(sp_f1, 4),
                spatial_cv_weighted_f1=round(sp_wf1, 4),
                random_cv_macro_f1=round(rand_f1, 4),
                spatial_leakage_gap=round(rand_f1 - sp_f1, 4),
                fit_predict_ms=round(elapsed_ms, 1),
            )
        )
        oof_preds_by_model[model_name] = oof_spatial

    rows.sort(key=lambda r: (r.spatial_cv_macro_f1, r.spatial_cv_accuracy), reverse=True)
    best_row = rows[0]
    best_name = best_row.model_name
    best_oof = oof_preds_by_model[best_name]
    valid_oof = best_oof >= 0

    cm = confusion_matrix(y[valid_oof], best_oof[valid_oof], labels=classes_present)
    class_names = [landcover_names[c] for c in classes_present]
    cls_rep = classification_report(
        y[valid_oof],
        best_oof[valid_oof],
        labels=classes_present,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cname: {
            "precision": round(float(cls_rep[cname]["precision"]), 4),
            "recall": round(float(cls_rep[cname]["recall"]), 4),
            "f1": round(float(cls_rep[cname]["f1-score"]), 4),
            "support": int(cls_rep[cname]["support"]),
        }
        for cname in class_names
        if cname in cls_rep
    }

    tr_i, va_i = first_spatial_split
    perm_model = clone(candidates[best_name])
    perm_model.fit(X[tr_i], y[tr_i])
    perm = permutation_importance(
        perm_model,
        X[va_i],
        y[va_i],
        scoring="f1_macro",
        n_repeats=4,
        random_state=random_state,
        n_jobs=1,
    )
    perm_imp = {
        fname: round(max(0.0, float(val)), 5)
        for fname, val in sorted(zip(FEATURE_NAMES, perm.importances_mean), key=lambda kv: kv[1], reverse=True)
    }

    best_est = clone(candidates[best_name])
    best_est.fit(X, y)

    return MLBenchmarkReport(
        best_model_name=best_name,
        best_estimator=best_est,
        classes_present=classes_present,
        class_names=class_names,
        rows=rows,
        confusion_matrix=cm,
        per_class_metrics=per_class,
        permutation_importances=perm_imp,
        spatial_cv_accuracy=best_row.spatial_cv_accuracy,
        spatial_cv_macro_f1=best_row.spatial_cv_macro_f1,
        random_cv_macro_f1=best_row.random_cv_macro_f1,
        spatial_leakage_gap=best_row.spatial_leakage_gap,
        n_train_samples=int(len(y)),
        n_spatial_blocks=int(len(unique_blocks)),
    )


def predict_with_uncertainty(estimator: Any, feature_cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict class raster (H, W) and normalized Shannon entropy uncertainty [0, 1]."""
    h, w, n_feat = feature_cube.shape
    X_flat = np.nan_to_num(feature_cube.reshape(-1, n_feat), nan=0.0, posinf=0.0, neginf=0.0)
    preds = estimator.predict(X_flat).reshape(h, w).astype(np.int32)

    if hasattr(estimator, "predict_proba"):
        probs = np.clip(estimator.predict_proba(X_flat), 1e-7, 1.0)
        n_cls = max(probs.shape[1], 2)
        entropy = -np.sum(probs * np.log(probs), axis=1) / np.log(n_cls)
        uncertainty = np.clip(entropy.reshape(h, w), 0.0, 1.0).astype(np.float32)
    else:
        uncertainty = np.zeros((h, w), dtype=np.float32)

    return preds, uncertainty
