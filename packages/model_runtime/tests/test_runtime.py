from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from model_runtime import (
    Encoder,
    FeatureError,
    FeatureSpec,
    ReasonTemplates,
    Standardizer,
    load_bundle,
    resolve_bundle_dir,
)
from model_runtime.models import LinearLayout, LogisticModel

REPO = Path(__file__).resolve().parents[3]
ARTIFACTS = REPO / "ml" / "artifacts"


def _encoder() -> Encoder:
    return Encoder(
        [
            FeatureSpec(
                "Fault", "binary", ("Fault__PH",), positive="Policy Holder", negative="Third Party"
            ),
            FeatureSpec("Band", "ordinal", ("Band",), order=("low", "mid", "high")),
            FeatureSpec("Kind", "onehot", ("Kind__a", "Kind__b"), categories=("a", "b")),
            FeatureSpec("Age", "numeric", ("Age",), allow_missing=True, missing_values=(0.0,)),
            FeatureSpec("Gap", "numeric", ("Gap",)),
        ]
    )


def test_encoder_maps_values_and_missing_age() -> None:
    x = _encoder().transform(
        [
            {"Fault": "Policy Holder", "Band": "high", "Kind": "b", "Age": 0, "Gap": 3},
            {"Fault": "Third Party", "Band": "low", "Kind": "a", "Age": 40, "Gap": 0},
        ]
    )
    assert x[0, :4].tolist() == [1.0, 2.0, 0.0, 1.0]
    assert np.isnan(x[0, 4])
    assert x[1, 4] == 40


@pytest.mark.parametrize(
    "record",
    [
        {"Fault": None, "Band": "low", "Kind": "a", "Age": 30, "Gap": 1},
        {"Fault": "Policy Holder", "Band": "unknown", "Kind": "a", "Age": 30, "Gap": 1},
        {"Fault": "Policy Holder", "Band": "low", "Kind": "zzz", "Age": 30, "Gap": 1},
        {"Fault": "Policy Holder", "Band": "low", "Kind": "a", "Age": 30, "Gap": None},
    ],
)
def test_encoder_refuses_missing_or_unknown_values(record: dict) -> None:
    with pytest.raises(FeatureError):
        _encoder().transform([record])


def test_linear_contributions_sum_to_margin() -> None:
    enc = _encoder()
    rng = np.random.default_rng(0)
    recs = [
        {
            "Fault": rng.choice(["Policy Holder", "Third Party"]),
            "Band": rng.choice(["low", "mid", "high"]),
            "Kind": rng.choice(["a", "b"]),
            "Age": int(rng.choice([0, 25, 50])),
            "Gap": int(rng.integers(0, 60)),
        }
        for _ in range(50)
    ]
    x = enc.transform(recs)
    layout = LinearLayout(
        n_columns=len(enc.columns), ordinal_levels={1: 3}, missing_indicators=(4,)
    )
    expanded = layout.expand(x)
    model = LogisticModel(
        layout, Standardizer.fit(expanded), rng.normal(size=expanded.shape[1]), -2.0
    )
    contrib = model.contributions(x)
    assert contrib.shape == (50, len(enc.columns) + 1)
    assert np.allclose(contrib.sum(axis=1), model.margin(x))
    again = LogisticModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert np.allclose(again.margin(x), model.margin(x))


def test_reason_templates_render_values_ranges_and_defaults() -> None:
    t = ReasonTemplates(
        {
            "features": {
                "Make": {
                    "values": {"Accura": "Make ({display}) flagged"},
                    "default": "Rare make ({display})",
                },
                "Gap": {
                    "ranges": [
                        {"max": 7, "text": "Within a week"},
                        {"min": 7, "text": "{weeks} weeks"},
                    ],
                    "missing": "No dates",
                },
            },
            "display": {"Make": {"Accura": "Acura"}},
        }
    )
    assert t.sentence("Make", "Accura") == "Make (Acura) flagged"
    assert t.sentence("Make", "Ferrari") == "Rare make (Ferrari)"
    assert t.sentence("Gap", 3) == "Within a week"
    assert t.sentence("Gap", 21) == "3 weeks"
    assert t.sentence("Gap", None) == "No dates"


@pytest.mark.skipif(not (ARTIFACTS / "LATEST").exists(), reason="no committed model bundle yet")
def test_committed_bundle_loads_and_scores_a_claim() -> None:
    """The bundle in ml/artifacts/LATEST loads exactly as the scorer will load it."""
    model = load_bundle(resolve_bundle_dir(ARTIFACTS))
    record = {
        "Fault": "Policy Holder",
        "BasePolicy": "All Perils",
        "VehicleCategory": "Sedan",
        "VehiclePrice": "20000 to 29000",
        "Make": "Honda",
        "AgeOfVehicle": "7 years",
        "Deductible": 400,
        "Days_Policy_Accident": "more than 30",
        "Days_Policy_Claim": "more than 30",
        "PastNumberOfClaims": "none",
        "AddressChange_Claim": "no change",
        "NumberOfCars": "1 vehicle",
        "AgentType": "External",
        "PoliceReportFiled": "No",
        "WitnessPresent": "No",
        "AccidentArea": "Urban",
        "Age": 34,
        "claim_gap_days": 5,
    }
    needed = {f.name for f in model.encoder.features}
    result = model.score([{k: v for k, v in record.items() if k in needed}])[0]
    assert result.tier in ("high", "medium", "low")
    assert 0 <= result.percentile <= 99
    assert result.model_version == (ARTIFACTS / "LATEST").read_text().strip()


@pytest.mark.skipif(not (ARTIFACTS / "LATEST").exists(), reason="no committed model bundle yet")
def test_with_reference_recalibrates_tiers_and_percentiles() -> None:
    model = load_bundle(resolve_bundle_dir(ARTIFACTS))
    margins = np.linspace(-6, 0, 1000)
    clone = model.with_reference(margins)
    tiers = clone.tier_of(margins)
    assert abs(tiers.count("high") / len(margins) - 0.05) < 0.01
    assert abs(tiers.count("medium") / len(margins) - 0.15) < 0.01
    assert clone.percentile_of(np.array([0.0]))[0] == 99
    assert model.thresholds != clone.thresholds  # the original is untouched
