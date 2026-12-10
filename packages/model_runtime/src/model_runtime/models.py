"""Model wrappers with one interface: raw log-odds margin and per-column contributions.

Contributions are exact SHAP values in log-odds space (TreeSHAP from the boosters'
own contribution output; coefficient times standardised value for the linear model).
The last contribution column is the bias, so each row sums to the margin.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from model_runtime.encoding import Standardizer


class MarginModel(Protocol):
    model_type: str

    def margin(self, x: np.ndarray) -> np.ndarray: ...

    def contributions(self, x: np.ndarray) -> np.ndarray: ...


class XGBoostModel:
    model_type = "xgboost"

    def __init__(self, booster: Any, columns: list[str]):
        import xgboost as xgb

        self._xgb = xgb
        self.booster = booster
        self.columns = columns

    @staticmethod
    def load(path: Path, columns: list[str]) -> XGBoostModel:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(path))
        booster.set_param({"nthread": 1})
        return XGBoostModel(booster, columns)

    def _dmatrix(self, x: np.ndarray) -> Any:
        return self._xgb.DMatrix(x, feature_names=self.columns, missing=np.nan)

    def margin(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.booster.predict(self._dmatrix(x), output_margin=True), dtype=np.float64
        )

    def contributions(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.booster.predict(self._dmatrix(x), pred_contribs=True), dtype=np.float64
        )


class LightGBMModel:
    model_type = "lightgbm"

    def __init__(self, booster: Any):
        self.booster = booster

    @staticmethod
    def load(path: Path) -> LightGBMModel:
        import lightgbm as lgb

        return LightGBMModel(lgb.Booster(model_file=str(path)))

    def margin(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(x, raw_score=True, num_threads=1), dtype=np.float64)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.booster.predict(x, pred_contrib=True, num_threads=1), dtype=np.float64
        )


@dataclass(frozen=True)
class LinearLayout:
    """How encoded columns are expanded before the linear model.

    Ordinal band columns become one indicator per level (so the baseline isn't forced
    to be linear in band order), and columns that may be missing get an "is missing"
    indicator. Every expanded column keeps a pointer to the encoded column it came from,
    so contributions add back up per encoded column.
    """

    n_columns: int
    ordinal_levels: dict[int, int] = field(default_factory=dict)
    missing_indicators: tuple[int, ...] = ()

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> LinearLayout:
        return LinearLayout(
            n_columns=int(d["n_columns"]),
            ordinal_levels={int(k): int(v) for k, v in d.get("ordinal_levels", {}).items()},
            missing_indicators=tuple(int(i) for i in d.get("missing_indicators", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_columns": self.n_columns,
            "ordinal_levels": {str(k): v for k, v in self.ordinal_levels.items()},
            "missing_indicators": list(self.missing_indicators),
        }

    def owners(self) -> np.ndarray:
        own: list[int] = []
        for j in range(self.n_columns):
            own.extend([j] * self.ordinal_levels.get(j, 1))
        own.extend(self.missing_indicators)
        return np.asarray(own, dtype=int)

    def expand(self, x: np.ndarray) -> np.ndarray:
        cols: list[np.ndarray] = []
        for j in range(self.n_columns):
            levels = self.ordinal_levels.get(j)
            if levels is None:
                cols.append(x[:, j])
            else:
                cols.extend((x[:, j] == lvl).astype(np.float64) for lvl in range(levels))
        cols.extend(np.isnan(x[:, j]).astype(np.float64) for j in self.missing_indicators)
        return np.column_stack(cols)


class LogisticModel:
    """Logistic regression on expanded, median-imputed, standardised columns (stored as JSON)."""

    model_type = "logistic"

    def __init__(
        self, layout: LinearLayout, standardizer: Standardizer, coef: np.ndarray, intercept: float
    ):
        self.layout = layout
        self.standardizer = standardizer
        self.coef = coef
        self.intercept = intercept
        self._owners = layout.owners()

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> LogisticModel:
        return LogisticModel(
            LinearLayout.from_dict(d["layout"]),
            Standardizer.from_dict(d["standardizer"]),
            np.asarray(d["coef"], dtype=np.float64),
            float(d["intercept"]),
        )

    @staticmethod
    def load(path: Path) -> LogisticModel:
        return LogisticModel.from_dict(json.loads(path.read_text()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout.to_dict(),
            "standardizer": self.standardizer.to_dict(),
            "coef": [float(c) for c in self.coef],
            "intercept": self.intercept,
        }

    def _z(self, x: np.ndarray) -> np.ndarray:
        return self.standardizer.transform(self.layout.expand(x))

    def margin(self, x: np.ndarray) -> np.ndarray:
        return self._z(x) @ self.coef + self.intercept

    def contributions(self, x: np.ndarray) -> np.ndarray:
        per_expanded = self._z(x) * self.coef
        out = np.zeros((x.shape[0], self.layout.n_columns + 1))
        for k, owner in enumerate(self._owners):
            out[:, owner] += per_expanded[:, k]
        out[:, -1] = self.intercept
        return out


class EnsembleModel:
    """Weighted average of component models' log-odds (and of their exact contributions)."""

    model_type = "ensemble"

    def __init__(self, components: list[tuple[str, float, MarginModel]]):
        if not components:
            raise ValueError("An ensemble needs at least one component")
        self.components = components

    def margin(self, x: np.ndarray) -> np.ndarray:
        return np.sum([w * m.margin(x) for _, w, m in self.components], axis=0)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        return np.sum([w * m.contributions(x) for _, w, m in self.components], axis=0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))
