from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Protocol

import numpy as np
from boruta import BorutaPy
from scipy.stats import kendalltau, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis

from jepa_fm.evals.targets import Target, structured_survival
from jepa_fm.evals.tasks import EndpointKind


class SelectorKind(StrEnum):
    NONE = "none"
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"
    LASSO = "lasso"
    ELASTICNET = "elasticnet"
    BORUTA = "boruta"
    RFE = "rfe"
    PCA = "pca"
    PLS = "pls"


class Selector(Protocol):
    kind: SelectorKind
    supports: frozenset[EndpointKind]

    def fit(self, x: np.ndarray, target: Target) -> Selector: ...

    def transform(self, x: np.ndarray) -> np.ndarray: ...

    def support(self) -> np.ndarray | None: ...


_ALL_KINDS = frozenset({EndpointKind.BINARY, EndpointKind.MULTICLASS, EndpointKind.SURVIVAL})
_LABEL_KINDS = frozenset({EndpointKind.BINARY, EndpointKind.MULTICLASS})


def cap_mask(mask: np.ndarray, scores: np.ndarray | None, max_features: int) -> np.ndarray:
    """Upper bound the number of kept columns, best score first"""
    keep = np.flatnonzero(mask)
    if keep.size <= max_features:
        return mask
    if scores is None:
        chosen = keep[:max_features]
    else:
        ranked = np.nan_to_num(
            np.ravel(np.asarray(scores, dtype=np.float64)),
            nan=-np.inf,
            posinf=-np.inf,
            neginf=-np.inf,
        )
        if ranked.size == mask.size:  # scores cover every input column
            ranking = keep[np.argsort(-ranked[keep], kind="stable")]
        elif ranked.size == keep.size:  # scores cover the kept columns only
            ranking = keep[np.argsort(-ranked, kind="stable")]
        else:
            raise ValueError(
                f"scores has {ranked.size} entries, expected {mask.size} per input column "
                f"or {keep.size} per kept column"
            )
        chosen = ranking[:max_features]
    capped = np.zeros(mask.shape, dtype=bool)
    capped[chosen] = True
    return capped


def _selected_mask(coefs: np.ndarray, kind: str, max_features: int) -> np.ndarray:
    strengths = np.abs(np.ravel(coefs))
    mask = strengths > 0
    if not mask.any():
        print(f"{kind}: no feature selected, keeping top {max_features} by variance")
        mask = np.ones_like(mask)
    return cap_mask(mask, strengths, max_features)


class _Selector:
    kind: SelectorKind
    supports: frozenset[EndpointKind] = _ALL_KINDS

    def __init__(
        self,
        kind: SelectorKind,
        params: Mapping[str, object] | None,
        seed: int,
        max_features: int,
    ) -> None:
        self.kind = kind
        self.params: dict[str, object] = dict(params or {})
        self.seed = seed
        self.max_features = max_features

    def _check(self, target: Target) -> EndpointKind:
        resolved = EndpointKind(target.kind)
        if resolved not in self.supports:
            raise ValueError(f"{self.kind}: does not support target kind {resolved}")
        return resolved


class _ColumnSelector(_Selector):
    criterion = "score"

    def fit(self, x: np.ndarray, target: Target) -> _ColumnSelector:
        self._check(target)
        mask, scores = self._select(x, target)
        if not mask.any():
            print(
                f"{self.kind}: no feature selected, "
                f"keeping top {self.max_features} by {self.criterion}"
            )
            mask = np.ones(x.shape[1], dtype=bool)
            scores = x.var(axis=0)
        self._mask = cap_mask(mask, scores, self.max_features)
        self._columns = np.flatnonzero(self._mask)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x[:, self._columns]

    def support(self) -> np.ndarray | None:
        return self._mask

    def _select(self, x: np.ndarray, target: Target) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError

    _mask: np.ndarray
    _columns: np.ndarray


class _KeepAll(_Selector):
    supports = _ALL_KINDS

    def fit(self, x: np.ndarray, target: Target) -> _KeepAll:
        self._check(target)
        print(f"{self.kind}: keeping all {x.shape[1]} features (uncapped baseline)")
        self._mask = np.ones(x.shape[1], dtype=bool)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x

    def support(self) -> np.ndarray | None:
        return self._mask

    _mask: np.ndarray


def _pearson_matrix(x: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.corrcoef(x, rowvar=False))


def _spearman_matrix(x: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(spearmanr(x, axis=0).statistic, dtype=np.float64))


def _kendall_matrix(x: np.ndarray) -> np.ndarray:
    width = x.shape[1]
    corr = np.eye(width)
    for i in range(width):
        for j in range(i + 1, width):
            value = kendalltau(x[:, i], x[:, j]).statistic
            corr[i, j] = value
            corr[j, i] = value
    return corr


def _redundancy(corr: np.ndarray, threshold: float) -> np.ndarray:
    mask = np.zeros(corr.shape[0], dtype=bool)
    for column in range(corr.shape[0]):
        if not mask.any() or np.nanmax(np.abs(corr[column, mask])) <= threshold:
            mask[column] = True
    return mask


def _target_correlation(x: np.ndarray, values: np.ndarray, kind: SelectorKind) -> np.ndarray:
    """One correlation per column, i.e. the last row of the joined matrix without itself"""
    labels = np.ravel(values)
    if kind is SelectorKind.KENDALL:
        scores = [kendalltau(x[:, j], labels).statistic for j in range(x.shape[1])]
    else:
        joined = np.column_stack([x, labels])
        corr = _spearman_matrix(joined) if kind is SelectorKind.SPEARMAN else _pearson_matrix(joined)
        scores = corr[-1, :-1]
    return np.ravel(np.asarray(scores, dtype=np.float64))


class _Correlation(_ColumnSelector):
    # ranks columns against label_vector(), i.e. the event indicator on a survival target
    supports = _ALL_KINDS
    criterion = "|corr|"

    def _select(self, x: np.ndarray, target: Target) -> tuple[np.ndarray, np.ndarray | None]:
        values = np.asarray(target.label_vector(), dtype=np.float64)
        threshold = float(self.params.get("threshold", 0.9))
        if self.kind is SelectorKind.PEARSON:
            corr = _pearson_matrix(x)
        elif self.kind is SelectorKind.SPEARMAN:
            corr = _spearman_matrix(x)
        else:
            corr = _kendall_matrix(x)
        scores = np.abs(_target_correlation(x, values, self.kind))
        return _redundancy(corr, threshold), scores


class _PCA(_Selector):
    supports = _ALL_KINDS

    def fit(self, x: np.ndarray, target: Target) -> _PCA:
        self._check(target)
        n_components = int(self.params.get("n_components", 15))
        self._model = PCA(
            n_components=min(n_components, x.shape[0], x.shape[1]), random_state=self.seed
        ).fit(x)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self._model.transform(x)

    def support(self) -> np.ndarray | None:
        return None

    _model: PCA


class _PLS(_Selector):
    supports = _LABEL_KINDS

    def fit(self, x: np.ndarray, target: Target) -> _PLS:
        self._check(target)
        n_components = int(self.params.get("n_components", 5))
        one_hot = np.eye(target.n_classes)[target.label_vector()]
        self._model = PLSRegression(
            n_components=min(n_components, x.shape[0], x.shape[1]), scale=False
        ).fit(x, one_hot)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self._model.transform(x)

    def support(self) -> np.ndarray | None:
        return None

    _model: PLSRegression


def _is_list(value: object) -> bool:
    return isinstance(value, (list, tuple))


class _L1(_ColumnSelector):
    supports = _ALL_KINDS
    criterion = "|coef|"

    def _logistic(self, x: np.ndarray, target: Target) -> np.ndarray:
        strength = self.params.get("C", 0.5)
        ratio = self.params.get("l1_ratio", 1.0 if self.kind is SelectorKind.LASSO else 0.5)
        searched = _is_list(strength) or _is_list(ratio)
        if searched:
            model: LogisticRegression | LogisticRegressionCV = LogisticRegressionCV(
                Cs=[float(c) for c in strength] if _is_list(strength) else [float(strength)],
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed),
                scoring="roc_auc",
                solver="saga",
                l1_ratios=[float(r) for r in ratio] if _is_list(ratio) else [float(ratio)],
                max_iter=5000,
            )
        else:
            model = LogisticRegression(
                solver="saga", l1_ratio=float(ratio), C=float(strength), max_iter=5000
            )
        model.fit(x, target.label_vector())
        if isinstance(model, LogisticRegressionCV):
            print(f"{self.kind}: inner CV picked C={float(np.ravel(model.C_)[0]):.3g}")
        return np.asarray(model.coef_, dtype=np.float64)

    def _coxnet(self, x: np.ndarray, target: Target) -> np.ndarray:
        strength = self.params.get("alpha", 0.01)
        ratio = self.params.get("l1_ratio", 1.0 if self.kind is SelectorKind.LASSO else 0.5)
        model = CoxnetSurvivalAnalysis(
            l1_ratio=float(ratio),
            alphas=[float(a) for a in strength] if _is_list(strength) else [float(strength)],
        ).fit(x, structured_survival(target))
        coefs = np.asarray(model.coef_, dtype=np.float64)
        return coefs[:, -1] if coefs.ndim == 2 else coefs

    def _select(self, x: np.ndarray, target: Target) -> tuple[np.ndarray, np.ndarray | None]:
        kind = EndpointKind(target.kind)
        coefs = self._coxnet(x, target) if kind is EndpointKind.SURVIVAL else self._logistic(x, target)
        strengths = np.abs(coefs).sum(axis=0) if coefs.ndim == 2 else np.abs(coefs)
        return _selected_mask(strengths, self.kind, self.max_features), strengths


class _Boruta(_ColumnSelector):
    supports = _LABEL_KINDS
    criterion = "importance"

    def _select(self, x: np.ndarray, target: Target) -> tuple[np.ndarray, np.ndarray | None]:
        model = BorutaPy(
            RandomForestClassifier(n_jobs=-1, random_state=self.seed),
            max_iter=int(self.params.get("max_iter", 100)),  # type: ignore[arg-type]
            random_state=self.seed,
            verbose=0,
        )
        model.fit(x, target.label_vector())
        self._model = model
        importance = np.mean(np.asarray(model.importance_history_, dtype=np.float64), axis=0)
        return np.asarray(model.support_, dtype=bool), importance


class _RFE(_ColumnSelector):
    # like _Correlation: label_vector() is the event indicator on a survival target
    supports = _ALL_KINDS
    criterion = "ranking"

    def _select(self, x: np.ndarray, target: Target) -> tuple[np.ndarray, np.ndarray | None]:
        model = RFE(
            LogisticRegression(max_iter=5000),
            n_features_to_select=int(self.params.get("n_features", self.max_features)),
            step=float(self.params.get("step", 0.1)),
        ).fit(x, target.label_vector())
        self._model = model
        return np.asarray(model.support_, dtype=bool), -np.asarray(model.ranking_, dtype=np.float64)


_BUILDERS: dict[SelectorKind, type[_Selector]] = {
    SelectorKind.NONE: _KeepAll,
    SelectorKind.PEARSON: _Correlation,
    SelectorKind.SPEARMAN: _Correlation,
    SelectorKind.KENDALL: _Correlation,
    SelectorKind.LASSO: _L1,
    SelectorKind.ELASTICNET: _L1,
    SelectorKind.BORUTA: _Boruta,
    SelectorKind.RFE: _RFE,
    SelectorKind.PCA: _PCA,
    SelectorKind.PLS: _PLS,
}


def make_selector(
    kind: str | SelectorKind,
    params: Mapping[str, object] | None = None,
    seed: int = 0,
    max_features: int = 32,
) -> Selector:
    if max_features <= 0:
        raise ValueError(f"max_features must be positive, got {max_features}")
    try:
        resolved = SelectorKind(kind)
    except ValueError:
        options = ", ".join(member.value for member in SelectorKind)
        raise ValueError(f"unknown selector kind {kind!r}; expected one of {options}") from None
    return _BUILDERS[resolved](resolved, params, seed, max_features)


def lasso_path(
    x: np.ndarray, target: Target, l1_ratio: float, n_alphas: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    alphas = np.logspace(3, -3, n_alphas)
    if EndpointKind(target.kind) is EndpointKind.SURVIVAL:
        model = CoxnetSurvivalAnalysis(alphas=list(alphas), l1_ratio=l1_ratio)
        model.fit(x, structured_survival(target))
        return alphas, np.asarray(model.coef_, dtype=np.float64).T
    path = []
    for alpha in alphas:
        model = LogisticRegression(
            solver="saga", l1_ratio=l1_ratio, C=1.0 / float(alpha), max_iter=5000
        ).fit(x, target.label_vector())
        coefs = np.asarray(model.coef_, dtype=np.float64)
        path.append(coefs.sum(axis=0) if coefs.ndim == 2 else coefs)
    return alphas, np.stack(path)
