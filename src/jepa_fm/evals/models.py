from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol

import numpy as np
from scipy.linalg import qr
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cross_decomposition import PLSRegression
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from xgboost import XGBClassifier

from jepa_fm.evals.targets import Target, structured_survival, subset
from jepa_fm.evals.tasks import EndpointKind


class ModelKind(StrEnum):
    KNN = "knn"
    GNB = "gnb"
    LOGREG = "logreg"
    RIDGE = "ridge"
    LASSO = "lasso"
    ELASTICNET = "elasticnet"
    PLS = "pls"
    RF = "rf"
    XGB = "xgb"
    SVM_LINEAR = "svm_linear"
    SVM_RBF = "svm_rbf"
    COX = "cox"
    COXNET = "coxnet"


class ProbeModel(Protocol):
    kind: ModelKind
    supports: frozenset[EndpointKind]

    def fit(self, x: np.ndarray, target: Target) -> ProbeModel: ...

    def score(self, x: np.ndarray) -> np.ndarray: ...


_LABEL_KINDS = frozenset({EndpointKind.BINARY, EndpointKind.MULTICLASS})
_SURVIVAL_KINDS = frozenset({EndpointKind.SURVIVAL})

TARGET_KINDS: dict[ModelKind, frozenset[EndpointKind]] = {
    ModelKind.KNN: _LABEL_KINDS,
    ModelKind.GNB: _LABEL_KINDS,
    ModelKind.LOGREG: _LABEL_KINDS,
    ModelKind.RIDGE: _LABEL_KINDS,
    ModelKind.LASSO: _LABEL_KINDS,
    ModelKind.ELASTICNET: _LABEL_KINDS,
    ModelKind.PLS: _LABEL_KINDS,
    ModelKind.RF: _LABEL_KINDS,
    ModelKind.XGB: _LABEL_KINDS,
    ModelKind.SVM_LINEAR: _LABEL_KINDS,
    ModelKind.SVM_RBF: _LABEL_KINDS,
    ModelKind.COX: _SURVIVAL_KINDS,
    ModelKind.COXNET: _SURVIVAL_KINDS,
}

SELECTION_METRIC: dict[EndpointKind, str] = {
    EndpointKind.BINARY: "auc",
    EndpointKind.MULTICLASS: "auc_ovr_macro",
    EndpointKind.SURVIVAL: "c_index",
}


class _Model:
    kind: ModelKind
    supports: frozenset[EndpointKind] = _LABEL_KINDS

    def __init__(
        self, kind: ModelKind, params: Mapping[str, object] | None, seed: int
    ) -> None:
        self.kind = kind
        self.params = dict(params or {})
        self.seed = seed

    def _check(self, target: Target) -> EndpointKind:
        resolved = EndpointKind(target.kind)
        if resolved not in self.supports:
            raise ValueError(f"{self.kind}: does not support target kind {resolved}")
        return resolved

    def _param(self, name: str, default: object) -> object:
        return self.params.get(name, default)


def _logistic(l1_ratio: float, solver: str, strength: float) -> LogisticRegression:
    return LogisticRegression(
        solver=solver, l1_ratio=l1_ratio, C=strength, max_iter=5000
    )


def _depth(value: object) -> int | None:
    return None if value is None else int(value)  # type: ignore[arg-type]


def _grid(value: object) -> list[float] | None:
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else None  # type: ignore[union-attr]


def _folds(seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def _cv_logistic(
    grid: list[float], l1_ratio: float, solver: str, seed: int
) -> LogisticRegressionCV:
    # l1_ratios carries the penalty: (0,) is l2, (1,) is l1, in between is elasticnet
    return LogisticRegressionCV(
        Cs=grid,
        cv=_folds(seed),
        scoring="roc_auc",
        solver=solver,
        l1_ratios=(l1_ratio if solver == "saga" else 0.0,),
        max_iter=5000,
        random_state=seed,
    )


class _SklearnClassifier(_Model):
    def fit(self, x: np.ndarray, target: Target) -> _SklearnClassifier:
        self._check(target)
        labels = target.label_vector()
        self._n_classes = int(labels.max()) + 1
        self._estimator = self._build(x)
        self._estimator.fit(x, labels)
        if hasattr(self._estimator, "C_"):
            picked = float(np.ravel(self._estimator.C_)[0])
            print(f"{self.kind}: inner CV picked C={picked:.3g}")
        if hasattr(self._estimator, "best_params_"):
            print(f"{self.kind}: inner CV picked {self._estimator.best_params_}")
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if hasattr(self._estimator, "predict_proba"):
            proba = np.asarray(self._estimator.predict_proba(x), dtype=np.float64)
            if self._n_classes != 2:
                return proba
            positive = np.flatnonzero(np.asarray(self._estimator.classes_) == 1)
            return proba[:, positive[0]] if positive.size else np.zeros(x.shape[0])
        margins = np.asarray(self._estimator.decision_function(x), dtype=np.float64)
        return margins[:, 1] if margins.ndim == 2 and self._n_classes == 2 else margins

    def _build(self, x: np.ndarray) -> object:
        raise NotImplementedError

    _estimator: object
    _n_classes: int


class _KNN(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> KNeighborsClassifier:
        neighbors = int(self._param("n_neighbors", 5))  # type: ignore[arg-type]
        return KNeighborsClassifier(n_neighbors=min(neighbors, x.shape[0]))


class _GaussianNB(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> GaussianNB:
        return GaussianNB()


class _LogReg(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> LogisticRegression | LogisticRegressionCV:
        if self.kind is ModelKind.LOGREG:
            return _logistic(0.0, "lbfgs", 1e6)
        grid = _grid(self._param("C", 1.0))
        if grid is None:
            return _logistic(0.0, "lbfgs", float(self._param("C", 1.0)))  # type: ignore[arg-type]
        return _cv_logistic(grid, 0.0, "lbfgs", self.seed)


class _SagaLogReg(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> LogisticRegression | LogisticRegressionCV:
        ratio = 1.0 if self.kind is ModelKind.LASSO else float(self._param("l1_ratio", 0.5))  # type: ignore[arg-type]
        grid = _grid(self._param("C", 0.1))
        if grid is None:
            return _logistic(ratio, "saga", float(self._param("C", 0.1)))  # type: ignore[arg-type]
        return _cv_logistic(grid, ratio, "saga", self.seed)


class _PLS(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> PLSRegression:
        return PLSRegression(n_components=self._components(x), scale=False)

    def _components(self, x: np.ndarray) -> int:
        return min(
            int(self._param("n_components", 8)), x.shape[0], x.shape[1]  # type: ignore[arg-type]
        )

    def fit(self, x: np.ndarray, target: Target) -> _PLS:
        self._check(target)
        labels = target.label_vector()
        self._n_classes = int(labels.max()) + 1
        one_hot = np.eye(self._n_classes)[labels]
        self._estimator = self._build(x).fit(x, one_hot)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        predicted = np.asarray(self._estimator.predict(x), dtype=np.float64)
        return predicted[:, 1] if self._n_classes == 2 else predicted

    _estimator: PLSRegression


class _RandomForest(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=int(self._param("n_estimators", 500)),  # type: ignore[arg-type]
            min_samples_leaf=int(self._param("min_samples_leaf", 3)),  # type: ignore[arg-type]
            max_depth=_depth(self._param("max_depth", None)),
            random_state=self.seed,
            n_jobs=-1,
        )


class _XGBoost(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=int(self._param("n_estimators", 500)),  # type: ignore[arg-type]
            max_depth=int(self._param("max_depth", 3)),  # type: ignore[arg-type]
            learning_rate=float(self._param("learning_rate", 0.05)),  # type: ignore[arg-type]
            subsample=float(self._param("subsample", 0.8)),  # type: ignore[arg-type]
            colsample_bytree=float(self._param("colsample_bytree", 0.8)),  # type: ignore[arg-type]
            reg_lambda=float(self._param("reg_lambda", 1.0)),  # type: ignore[arg-type]
            random_state=self.seed,
            tree_method="hist",
            n_jobs=-1,
            verbosity=0,
        )


class _SVM(_SklearnClassifier):
    def _build(self, x: np.ndarray) -> SVC | GridSearchCV:
        kernel = "linear" if self.kind is ModelKind.SVM_LINEAR else "rbf"
        grid = _grid(self._param("C", 1.0))
        if grid is None:
            return SVC(kernel=kernel, C=float(self._param("C", 1.0)))  # type: ignore[arg-type]
        scoring = "roc_auc" if self._n_classes == 2 else "roc_auc_ovr"
        return GridSearchCV(
            SVC(kernel=kernel), {"C": grid}, scoring=scoring, cv=_folds(self.seed), refit=True
        )


class _SurvivalModel(_Model):
    supports: frozenset[EndpointKind] = _SURVIVAL_KINDS

    def _labels(self, target: Target) -> np.ndarray:
        self._check(target)
        return structured_survival(target)


# cox needs a design matrix the Newton step can invert, and the embeddings do not provide one:
# features are constant, duplicated, huge-scale or partly missing, and the `none` selector
# keeps all of them, so the matrix is wider than the number of rows
_DESIGN_STD_EPS = 1.0e-8  # a column this flat carries no signal and explodes when z-scored
_DESIGN_RANK_TOL = 1.0e-10  # relative |R_ii| cutoff of the QR pivot rank test
_FIT_ERRORS = (ValueError, ArithmeticError)


def _independent(z: np.ndarray) -> np.ndarray:
    """Indices of a maximal linearly independent subset, chosen by QR column pivoting"""
    factor, pivots = qr(z, mode="r", pivoting=True)
    diagonal = np.abs(np.diag(factor))
    if not diagonal.size or diagonal[0] <= 0.0:
        return np.zeros(0, dtype=np.intp)
    rank = int(np.count_nonzero(diagonal > _DESIGN_RANK_TOL * diagonal[0]))
    return np.sort(np.asarray(pivots, dtype=np.intp)[:rank])


def _design_columns(x: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column indices, means and scales of the finite, varying, independent columns"""
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    n_finite = finite.sum(axis=0)
    mean = np.where(finite, x, 0.0).sum(axis=0) / np.maximum(n_finite, 1)
    filled = np.where(finite, x, mean)  # non-finite entries take their column mean
    std = filled.std(axis=0)
    varying = np.flatnonzero((n_finite > 0) & np.isfinite(std) & (std > _DESIGN_STD_EPS))
    if not varying.size:
        raise ValueError(
            f"{label}: no finite, varying column among {x.shape[1]}: "
            f"every column is constant or non-finite"
        )
    scaled = (filled[:, varying] - mean[varying]) / std[varying]
    columns = varying[_independent(scaled)]
    if not columns.size:
        raise ValueError(
            f"{label}: the {varying.size} varying columns are linearly dependent"
        )
    return columns, mean[columns], std[columns]


def _apply_design(
    x: np.ndarray, columns: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Z-scored kept columns; a non-finite value on a scoring row takes the training mean"""
    selected = np.asarray(x, dtype=np.float64)[:, columns]
    filled = np.where(np.isfinite(selected), selected, mean)
    return (filled - mean) / scale


class _Cox(_SurvivalModel):
    def fit(self, x: np.ndarray, target: Target) -> _Cox:
        labels = self._labels(target)
        time = labels["time"]
        bad = ~np.isfinite(time) | (time <= 0.0)
        if bad.any():
            raise ValueError(
                f"{self.kind}: cox needs a finite positive time axis, "
                f"{int(np.count_nonzero(bad))} of {time.size} rows are not"
            )
        self._design = _design_columns(x, str(self.kind))
        design = _apply_design(x, *self._design)
        self.n_features_ = design.shape[1]
        self._estimator = self._build(design, target).fit(design, labels)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        scored = _apply_design(x, *self._design)
        return np.asarray(self._estimator.predict(scored), dtype=np.float64)

    def _pick_alpha(self, x: np.ndarray, target: Target) -> float:
        grid = _grid(self._param("alpha", 1.0))
        if grid is None:
            return float(self._param("alpha", 1.0))  # type: ignore[arg-type]
        event = np.asarray(target.event, dtype=bool)
        time = np.asarray(target.time, dtype=np.float64)
        splits = list(_folds(self.seed).split(x, event))
        scores: list[float] = []
        for alpha in grid:
            fold_scores = []
            for fold, (train, val) in enumerate(splits):
                try:
                    model = CoxPHSurvivalAnalysis(alpha=alpha, n_iter=100, ties="efron").fit(
                        x[train], structured_survival(subset(target, train))
                    )
                except _FIT_ERRORS as exc:  # an inner fold too degenerate to fit drops out
                    print(
                        f"[{self.kind}] alpha selection dropped inner fold {fold}: "
                        f"{' '.join(str(exc).split())}"
                    )
                    continue
                if event[val].any():
                    risk = model.predict(x[val])
                    fold_scores.append(concordance_index_censored(event[val], time[val], risk)[0])
            scores.append(float(np.mean(fold_scores)) if fold_scores else np.nan)
        if not np.isfinite(scores).any():
            return grid[0]
        best = grid[int(np.nanargmax(scores))]
        print(f"{self.kind}: inner CV picked alpha={best:.3g}")
        return best

    def _build(
        self, x: np.ndarray, target: Target
    ) -> CoxPHSurvivalAnalysis | CoxnetSurvivalAnalysis:
        if self.kind is ModelKind.COXNET:
            return CoxnetSurvivalAnalysis(
                l1_ratio=float(self._param("l1_ratio", 1.0)),  # type: ignore[arg-type]
                alphas=[float(self._param("alpha", 0.1))],  # type: ignore[list-item, arg-type]
            )
        return CoxPHSurvivalAnalysis(
            alpha=self._pick_alpha(x, target),
            n_iter=100,
            ties="efron",
        )

    n_features_: int  # the design width the estimator actually consumed
    _design: tuple[np.ndarray, np.ndarray, np.ndarray]
    _estimator: CoxPHSurvivalAnalysis | CoxnetSurvivalAnalysis


_BUILDERS: dict[ModelKind, type[_Model]] = {
    ModelKind.KNN: _KNN,
    ModelKind.GNB: _GaussianNB,
    ModelKind.LOGREG: _LogReg,
    ModelKind.RIDGE: _LogReg,
    ModelKind.LASSO: _SagaLogReg,
    ModelKind.ELASTICNET: _SagaLogReg,
    ModelKind.PLS: _PLS,
    ModelKind.RF: _RandomForest,
    ModelKind.XGB: _XGBoost,
    ModelKind.SVM_LINEAR: _SVM,
    ModelKind.SVM_RBF: _SVM,
    ModelKind.COX: _Cox,
    ModelKind.COXNET: _Cox,
}


def make_model(
    kind: str | ModelKind, params: Mapping[str, object] | None = None, seed: int = 0
) -> ProbeModel:
    try:
        resolved = ModelKind(kind)
    except ValueError:
        raise ValueError(
            f"unknown model kind {kind!r}; use one of {[member.value for member in ModelKind]}"
        ) from None
    model = _BUILDERS[resolved](resolved, params, seed)
    model.supports = TARGET_KINDS[resolved]
    return model


def _probabilities(score: np.ndarray) -> np.ndarray:
    proba = np.asarray(score, dtype=np.float64)
    if proba.ndim != 2:
        raise ValueError("multiclass scores must be a (n, k) matrix")
    if np.allclose(proba.sum(axis=1), 1.0):
        return proba
    return np.asarray(softmax(proba, axis=1), dtype=np.float64)


def _binary_metrics(target: Target, score: np.ndarray) -> dict[str, float]:
    labels = target.label_vector()
    positive = np.asarray(score, dtype=np.float64).ravel()
    present = np.unique(labels)
    if present.size < 2:
        print(f"metrics: {present.size} class in target, auc is nan")
        auc = float("nan")
    else:
        auc = float(roc_auc_score(labels, positive))
    return {
        "auc": auc,
        "n_pos": float(np.sum(labels == 1)),
        "n_neg": float(np.sum(labels == 0)),
    }


def _multiclass_metrics(target: Target, score: np.ndarray) -> dict[str, float]:
    labels = target.label_vector()
    proba = _probabilities(score)
    present = np.unique(labels)
    metrics: dict[str, float] = {}
    if present.size < 2:
        print(f"metrics: {present.size} class in target, auc is nan")
        metrics["auc_ovr_macro"] = float("nan")
    else:
        metrics["auc_ovr_macro"] = float(
            roc_auc_score(labels, proba, multi_class="ovr", average="macro")
        )
        per_class = roc_auc_score(labels, proba, multi_class="ovr", average=None)
        for label, value in zip(present, np.atleast_1d(per_class), strict=True):
            metrics[f"auc_class_{int(label)}"] = float(value)
    predicted = np.asarray(proba).argmax(axis=1)
    metrics["accuracy"] = float(accuracy_score(labels, predicted))
    metrics["f1_macro"] = float(f1_score(labels, predicted, average="macro"))
    return metrics


def _survival_metrics(target: Target, score: np.ndarray) -> dict[str, float]:
    labels = structured_survival(target)
    try:
        value = concordance_index_censored(
            labels["event"], labels["time"], np.asarray(score, dtype=np.float64).ravel()
        )[0]
        c_index = float(value)
    except ValueError:
        print("metrics: no comparable pairs, c_index is nan")
        c_index = float("nan")
    return {"c_index": c_index}


def score_metrics(target: Target, score: np.ndarray) -> dict[str, float]:
    kind = EndpointKind(target.kind)
    if kind is EndpointKind.SURVIVAL:
        return _survival_metrics(target, score)
    if kind is EndpointKind.BINARY:
        return _binary_metrics(target, score)
    return _multiclass_metrics(target, score)
