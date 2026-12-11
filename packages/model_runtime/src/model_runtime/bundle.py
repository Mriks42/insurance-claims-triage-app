"""Load a versioned model bundle and score claims.

A bundle directory (``ml/artifacts/<version>/``) holds JSON files plus the booster in
its native format. ``manifest.json`` lists a SHA-256 per file; loading verifies them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from model_runtime.encoding import Encoder, Standardizer
from model_runtime.models import (
    EnsembleModel,
    LightGBMModel,
    LogisticModel,
    MarginModel,
    XGBoostModel,
    sigmoid,
)
from model_runtime.reasons import ReasonGroup, ReasonTemplates

MODEL_FILES = {"xgboost": "model.json", "lightgbm": "model.txt", "logistic": "model_logistic.json"}
TIERS = ("high", "medium", "low")


class BundleError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Calibrator:
    method: str  # platt | isotonic | none
    a: float = 1.0
    b: float = 0.0
    x: tuple[float, ...] = ()
    y: tuple[float, ...] = ()

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Calibrator:
        return Calibrator(
            method=d["method"],
            a=float(d.get("a", 1.0)),
            b=float(d.get("b", 0.0)),
            x=tuple(d.get("x", ())),
            y=tuple(d.get("y", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        if self.method == "platt":
            return {"method": "platt", "a": self.a, "b": self.b}
        if self.method == "isotonic":
            return {"method": "isotonic", "x": list(self.x), "y": list(self.y)}
        return {"method": "none"}

    def __call__(self, margin: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            return sigmoid(self.a * margin + self.b)
        if self.method == "isotonic":
            return np.interp(margin, np.asarray(self.x), np.asarray(self.y))
        return sigmoid(margin)


@dataclass(frozen=True)
class Reason:
    feature: str
    value: Any
    sentence: str
    contribution: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "value": self.value,
            "sentence": self.sentence,
            "contribution": round(self.contribution, 6),
        }


@dataclass(frozen=True)
class ScoreResult:
    risk_score: float  # calibrated probability: stored and evaluated, never shown in the UI
    raw_margin: float
    tier: str
    percentile: int
    reasons: list[Reason]
    model_version: str
    feature_vector: list[float] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk_score": round(self.risk_score, 6),
            "raw_margin": round(self.raw_margin, 6),
            "tier": self.tier,
            "percentile": self.percentile,
            "reasons": [r.to_dict() for r in self.reasons],
            "model_version": self.model_version,
            "feature_vector": [round(v, 6) for v in self.feature_vector],
        }


class ScoringModel:
    """Everything needed to go from dataset-format claim features to a triage result."""

    def __init__(
        self,
        *,
        version: str,
        encoder: Encoder,
        model: MarginModel,
        calibrator: Calibrator,
        thresholds: Mapping[str, float],
        reference: np.ndarray,
        reasons: ReasonTemplates,
        similarity: Standardizer,
        top_reasons: int = 3,
    ):
        self.version = version
        self.encoder = encoder
        self.model = model
        self.calibrator = calibrator
        self.thresholds = {"high": float(thresholds["high"]), "medium": float(thresholds["medium"])}
        self.reference = np.sort(np.asarray(reference, dtype=np.float64))
        self.reasons = reasons
        self.similarity = similarity
        self.top_reasons = top_reasons
        self._groups = encoder.column_groups()
        # reason units: grouped features become one sentence, the rest stay one per feature
        names = set(encoder.feature_names)
        grouped = [g for g in reasons.groups if set(g.features) <= names]
        in_group = {f for g in grouped for f in g.features}
        self._units: list[tuple[str, tuple[str, ...], ReasonGroup | None]] = [
            (g.name, g.features, g) for g in grouped
        ] + [(f, (f,), None) for f in encoder.feature_names if f not in in_group]
        # a derived flag that is "Yes" absorbs its ungrouped source features, so the panel shows
        # "Policyholder at fault with no police report filed" once rather than beside its parts
        single = {f for f in encoder.feature_names if f not in in_group}
        self._absorbs = {
            flag: [s for s in sources if s in single]
            for flag, sources in encoder.flag_sources.items()
        }

    def with_reference(
        self, margins: Sequence[float], high_share: float = 0.05, medium_share: float = 0.15
    ) -> ScoringModel:
        """Same model, but tiers and percentiles relative to another score distribution.

        Used to recalibrate to the claims being triaged (scores only, no labels), so roughly
        5% / 15% / 80% land in High / Medium / Low even when the population has drifted.
        """
        ref = np.sort(np.asarray(margins, dtype=np.float64))
        if len(ref) < 20:
            raise ValueError("A reference needs at least 20 scores")
        thresholds = {
            "high": float(np.quantile(ref, 1 - high_share)),
            "medium": float(np.quantile(ref, 1 - high_share - medium_share)),
        }
        clone = ScoringModel.__new__(ScoringModel)
        clone.__dict__.update(self.__dict__)
        clone.thresholds = thresholds
        clone.reference = ref
        return clone

    # --- pieces -----------------------------------------------------------------------
    def encode(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return self.encoder.transform(records)

    def margin(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return self.model.margin(self.encode(records))

    def tier_of(self, margin: np.ndarray) -> list[str]:
        return [
            "high"
            if m >= self.thresholds["high"]
            else "medium"
            if m >= self.thresholds["medium"]
            else "low"
            for m in margin
        ]

    def percentile_of(self, margin: np.ndarray) -> np.ndarray:
        """Share of reference (validation-period) claims with a strictly lower score, 0–99."""
        below = np.searchsorted(self.reference, margin, side="left")
        pct = np.floor(100.0 * below / len(self.reference)).astype(int)
        return np.clip(pct, 0, 99)

    def feature_contributions(self, x: np.ndarray) -> dict[str, np.ndarray]:
        contrib = self.model.contributions(x)
        return {name: contrib[:, idx].sum(axis=1) for name, idx in self._groups.items()}

    # --- full scoring -----------------------------------------------------------------
    def score(self, records: Sequence[Mapping[str, Any]]) -> list[ScoreResult]:
        if not records:
            return []
        x = self.encode(records)
        margin = self.model.margin(x)
        prob = self.calibrator(margin)
        tiers = self.tier_of(margin)
        pct = self.percentile_of(margin)
        per_feature = self.feature_contributions(x)
        per_unit = {
            name: np.sum([per_feature[m] for m in members], axis=0)
            for name, members, _ in self._units
        }
        unit_info = {name: (members, group) for name, members, group in self._units}
        vectors = self.similarity.transform(x)
        out: list[ScoreResult] = []
        for i, rec in enumerate(records):
            contrib = {name: float(v[i]) for name, v in per_unit.items()}
            for flag, sources in self._absorbs.items():
                if self.encoder.value_of(rec, flag) == "Yes":
                    for s in sources:
                        contrib[flag] += contrib.pop(s, 0.0)
            positives = sorted(
                ((name, c) for name, c in contrib.items() if c > 1e-9),
                key=lambda kv: kv[1],
                reverse=True,
            )[: self.top_reasons]
            reasons = []
            for name, c in positives:
                members, group = unit_info[name]
                if group is None:
                    value = self.encoder.value_of(rec, name)
                    reasons.append(Reason(name, value, self.reasons.sentence(name, value), c))
                else:
                    values = {m: self.encoder.value_of(rec, m) for m in members}
                    reasons.append(Reason(name, values, group.sentence(values), c))
            out.append(
                ScoreResult(
                    risk_score=float(prob[i]),
                    raw_margin=float(margin[i]),
                    tier=tiers[i],
                    percentile=int(pct[i]),
                    reasons=reasons,
                    model_version=self.version,
                    feature_vector=[float(v) for v in vectors[i]],
                )
            )
        return out


def _load_model(family: str, path: Path, encoder: Encoder) -> MarginModel:
    if family == "xgboost":
        return XGBoostModel.load(path, encoder.columns)
    if family == "lightgbm":
        return LightGBMModel.load(path)
    if family == "logistic":
        return LogisticModel.load(path)
    raise BundleError(f"Unknown model family {family!r}")


def load_bundle(path: str | Path, *, verify: bool = True) -> ScoringModel:
    root = Path(path)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise BundleError(f"No manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text())
    if verify:
        for name, expected in manifest["files"].items():
            f = root / name
            if not f.exists():
                raise BundleError(f"Bundle file missing: {name}")
            if sha256_file(f) != expected:
                raise BundleError(f"Bundle file changed since training (hash mismatch): {name}")

    pre = json.loads((root / "preprocessing.json").read_text())
    encoder = Encoder.from_spec(pre)
    model_type = manifest["model_type"]
    model: MarginModel
    if model_type == "ensemble":
        spec = json.loads((root / "ensemble.json").read_text())
        model = EnsembleModel(
            [
                (
                    c["family"],
                    float(c["weight"]),
                    _load_model(c["family"], root / c["file"], encoder),
                )
                for c in spec["components"]
            ]
        )
    elif model_type in MODEL_FILES:
        model = _load_model(model_type, root / MODEL_FILES[model_type], encoder)
    else:
        raise BundleError(f"Unknown model type {model_type!r}")

    thresholds = json.loads((root / "thresholds.json").read_text())
    percentiles = json.loads((root / "percentiles.json").read_text())
    return ScoringModel(
        version=manifest["version"],
        encoder=encoder,
        model=model,
        calibrator=Calibrator.from_dict(json.loads((root / "calibration.json").read_text())),
        thresholds=thresholds,
        reference=np.asarray(percentiles["reference_margins"]),
        reasons=ReasonTemplates(json.loads((root / "reasons.json").read_text())),
        similarity=Standardizer.from_dict(pre["similarity"]),
    )


def resolve_bundle_dir(artifacts_dir: str | Path, version: str | None = None) -> Path:
    """Return ``artifacts_dir/<version>``, using the ``LATEST`` pointer when no version is given."""
    root = Path(artifacts_dir)
    if version is None:
        latest = root / "LATEST"
        if not latest.exists():
            raise BundleError(f"No LATEST file in {root}; run `make train` first")
        version = latest.read_text().strip()
    bundle_dir = root / version
    if not bundle_dir.is_dir():
        raise BundleError(f"Model bundle {bundle_dir} not found")
    return bundle_dir
