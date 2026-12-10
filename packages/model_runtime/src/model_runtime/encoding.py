"""Turn claim feature records (dataset-format values) into the model's numeric matrix.

The encoding is fully described by ``preprocessing.json`` in the model bundle, so the
same code serves training (``ml/``) and scoring (``apps/scorer``). There are no silent
defaults: a missing or unknown value raises ``FeatureError`` unless the spec allows it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


class FeatureError(ValueError):
    """A claim cannot be encoded: a required input is missing or has an unknown value."""


def column_slug(text: str) -> str:
    """Make a model-safe column name fragment (no spaces, brackets or commas)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


def rule_sources(rule: Mapping[str, Any]) -> list[str]:
    """Input fields a derived-flag rule reads, in first-use order."""
    if "all" in rule or "any" in rule:
        out: list[str] = []
        for r in rule.get("all", rule.get("any", [])):
            out.extend(s for s in rule_sources(r) if s not in out)
        return out
    return [rule["feature"]]


def eval_rule(rule: Mapping[str, Any], record: Mapping[str, Any], flag: str) -> bool:
    """Evaluate a flag rule: {"all": [...]}, {"any": [...]} or {"feature": f, "in": [values]}."""
    if "all" in rule:
        return all(eval_rule(r, record, flag) for r in rule["all"])
    if "any" in rule:
        return any(eval_rule(r, record, flag) for r in rule["any"])
    value = record.get(rule["feature"])
    if _is_missing(value):
        raise FeatureError(f"{rule['feature']} is required (used by {flag}) but missing")
    return str(value) in {str(v) for v in rule["in"]}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # binary | onehot | ordinal | numeric | flag (derived yes/no from a rule)
    columns: tuple[str, ...]
    positive: str | None = None
    negative: str | None = None
    categories: tuple[str, ...] = ()
    other: str | None = None
    order: tuple[str, ...] = ()
    missing_values: tuple[float, ...] = ()
    allow_missing: bool = False
    rule: Mapping[str, Any] | None = None

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> FeatureSpec:
        return FeatureSpec(
            name=d["name"],
            kind=d["kind"],
            columns=tuple(d["columns"]),
            positive=d.get("positive"),
            negative=d.get("negative"),
            categories=tuple(d.get("categories", ())),
            other=d.get("other"),
            order=tuple(d.get("order", ())),
            missing_values=tuple(d.get("missing_values", ())),
            allow_missing=bool(d.get("allow_missing", False)),
            rule=d.get("rule"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "columns": list(self.columns)}
        if self.kind == "binary":
            out.update(positive=self.positive, negative=self.negative)
        elif self.kind == "flag":
            out.update(positive=self.positive, negative=self.negative, rule=self.rule)
        elif self.kind == "onehot":
            out.update(categories=list(self.categories), other=self.other)
        elif self.kind == "ordinal":
            out.update(order=list(self.order))
        elif self.kind == "numeric":
            out.update(missing_values=list(self.missing_values), allow_missing=self.allow_missing)
        return out

    def is_missing(self, value: Any) -> bool:
        if _is_missing(value):
            return True
        if self.kind == "numeric" and self.missing_values:
            try:
                return float(value) in self.missing_values
            except (TypeError, ValueError):
                return False
        return False


class Encoder:
    """Encode records into a float matrix whose columns follow ``self.columns``."""

    def __init__(self, features: Sequence[FeatureSpec]):
        self.features = list(features)
        self.columns: list[str] = [c for f in self.features for c in f.columns]
        self.feature_names: list[str] = [f.name for f in self.features]
        self.column_feature: list[str] = [f.name for f in self.features for _ in f.columns]
        self.flag_sources: dict[str, list[str]] = {
            f.name: rule_sources(f.rule) for f in self.features if f.kind == "flag" and f.rule
        }
        required: list[str] = []
        for f in self.features:
            for name in self.flag_sources.get(f.name, [f.name]):
                if name not in required:
                    required.append(name)
        # dataset-format fields a caller must send (derived flags are computed here)
        self.required_inputs: list[str] = required

    def value_of(self, record: Mapping[str, Any], name: str) -> Any:
        """The value a feature takes for a record, computing derived flags ("Yes"/"No")."""
        spec = next((f for f in self.features if f.name == name), None)
        if spec is not None and spec.kind == "flag" and spec.rule is not None:
            return spec.positive if eval_rule(spec.rule, record, name) else spec.negative
        return record.get(name)

    @staticmethod
    def from_spec(spec: Mapping[str, Any]) -> Encoder:
        return Encoder([FeatureSpec.from_dict(d) for d in spec["features"]])

    def to_spec(self) -> dict[str, Any]:
        return {"features": [f.to_dict() for f in self.features], "columns": self.columns}

    def column_groups(self) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        for idx, name in enumerate(self.column_feature):
            groups.setdefault(name, []).append(idx)
        return groups

    def transform(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        n = len(records)
        out = np.zeros((n, len(self.columns)), dtype=np.float64)
        col = 0
        for f in self.features:
            if f.kind == "flag":
                values = [self.value_of(r, f.name) for r in records]
            else:
                values = [r.get(f.name) for r in records]
            width = len(f.columns)
            out[:, col : col + width] = self._encode_feature(f, values)
            col += width
        return out

    def _encode_feature(self, f: FeatureSpec, values: list[Any]) -> np.ndarray:
        n = len(values)
        if f.kind == "numeric":
            arr = np.empty((n, 1), dtype=np.float64)
            for i, v in enumerate(values):
                if f.is_missing(v):
                    if not f.allow_missing:
                        raise FeatureError(f"{f.name} is required but missing")
                    arr[i, 0] = np.nan
                else:
                    try:
                        arr[i, 0] = float(v)
                    except (TypeError, ValueError) as exc:
                        raise FeatureError(f"{f.name} must be a number, got {v!r}") from exc
            return arr

        missing = [i for i, v in enumerate(values) if _is_missing(v)]
        if missing:
            raise FeatureError(f"{f.name} is required but missing")
        str_values = [str(v) for v in values]

        if f.kind in ("binary", "flag"):
            allowed = sorted(v for v in (f.positive, f.negative) if v is not None)
            bad = sorted({v for v in str_values if v not in allowed})
            if bad:
                raise FeatureError(f"{f.name} has unknown value(s) {bad}; expected {allowed}")
            return np.array([[1.0 if v == f.positive else 0.0] for v in str_values])

        if f.kind == "ordinal":
            index = {v: i for i, v in enumerate(f.order)}
            bad = sorted({v for v in str_values if v not in index})
            if bad:
                raise FeatureError(f"{f.name} has unknown value(s) {bad}; expected {list(f.order)}")
            return np.array([[float(index[v])] for v in str_values])

        if f.kind == "onehot":
            index = {v: i for i, v in enumerate(f.categories)}
            arr = np.zeros((n, len(f.categories)), dtype=np.float64)
            for i, v in enumerate(str_values):
                j = index.get(v)
                if j is None:
                    if f.other is None:
                        raise FeatureError(
                            f"{f.name} has unknown value {v!r}; expected {list(f.categories)}"
                        )
                    j = index[f.other]
                arr[i, j] = 1.0
            return arr

        raise FeatureError(f"Unsupported feature kind {f.kind!r} for {f.name}")


@dataclass(frozen=True)
class Standardizer:
    """Median-impute then standardise: used for the similar-claims vector and the linear model."""

    impute: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @staticmethod
    def fit(x: np.ndarray) -> Standardizer:
        impute = np.nanmedian(x, axis=0)
        impute = np.where(np.isnan(impute), 0.0, impute)
        filled = np.where(np.isnan(x), impute, x)
        mean = filled.mean(axis=0)
        scale = filled.std(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return Standardizer(impute=impute, mean=mean, scale=scale)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Standardizer:
        return Standardizer(
            impute=np.asarray(d["impute"], dtype=np.float64),
            mean=np.asarray(d["mean"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "impute": [float(v) for v in self.impute],
            "mean": [float(v) for v in self.mean],
            "scale": [float(v) for v in self.scale],
        }

    def transform(self, x: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(x), self.impute, x)
        return (filled - self.mean) / self.scale
