"""The fraud label never reaches the code that builds display fields or description prompts."""

from __future__ import annotations

import ast
import datetime as dt
import inspect
from pathlib import Path

import numpy as np
import pytest
from faker import Faker
from pydantic import ValidationError
from triage_seed import descriptions, synth
from triage_seed.dataset import LabelLeakError, assert_no_label
from triage_seed.descriptions import (
    DescriptionInput,
    build_prompt,
    prompt_key,
    template_description,
)

ROW = {
    "Fault": "Policy Holder",
    "BasePolicy": "Collision",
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
    "Age": 41,
    "claim_gap_days": 4,
    "PolicyNumber": 123,
}
INPUT = dict(
    accident_area="urban",
    city="Dallas",
    state="TX",
    accident_weekday="Tuesday",
    fault="policy_holder",
    police_report_filed=False,
    witness_present=False,
    vehicle_year=2019,
    vehicle_make="Honda",
    vehicle_model="Accord",
    vehicle_category="Sedan",
    coverage="Collision",
)
FORBIDDEN_NAMES = {
    "FraudFound_P",
    "fraud_found",
    "ground_truth",
    "GroundTruth",
    "labels",
    "truth_engine",
}


def test_description_input_is_an_allow_list() -> None:
    with pytest.raises(ValidationError):
        DescriptionInput(**INPUT, FraudFound_P=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        DescriptionInput(**INPUT, is_fraud=True)  # type: ignore[call-arg]


def test_same_fields_give_the_same_prompt_whatever_the_outcome() -> None:
    # a fraud and a non-fraud claim with identical fields must be indistinguishable to the LLM
    fraud_claim, legit_claim = DescriptionInput(**INPUT), DescriptionInput(**INPUT)
    assert build_prompt(fraud_claim) == build_prompt(legit_claim)
    assert prompt_key(fraud_claim, "m") == prompt_key(legit_claim, "m")
    assert template_description(fraud_claim) == template_description(legit_claim)
    prompt = (descriptions.SYSTEM + build_prompt(fraud_claim)).lower()
    for word in ("fraudfound", "label", "ground truth", "suspicious"):
        assert word not in prompt


@pytest.mark.parametrize("module", [descriptions, synth])
def test_display_and_description_code_never_names_the_label(module: object) -> None:
    tree = ast.parse(Path(inspect.getfile(module)).read_text())  # type: ignore[arg-type]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    strings = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert not (names & FORBIDDEN_NAMES)
    assert not any(f in s for s in strings for f in ("FraudFound_P", "ground_truth"))


def test_display_generators_refuse_a_row_that_carries_the_label() -> None:
    rng, fake = np.random.default_rng(0), Faker()
    leaky = {**ROW, "FraudFound_P": 1}
    with pytest.raises(LabelLeakError):
        assert_no_label(leaky)
    with pytest.raises(LabelLeakError):
        synth.make_claimant(leaky, dt.date(2026, 1, 1), rng, fake)
    with pytest.raises(LabelLeakError):
        synth.make_policy(leaky, dt.date(2026, 1, 1), dt.date(2026, 1, 5), rng, set())
    with pytest.raises(LabelLeakError):
        synth.accident_location(leaky, rng, fake)


def test_claim_amount_cannot_take_a_label() -> None:
    params = set(inspect.signature(synth.claim_amount).parameters)
    assert params == {"vehicle_value", "coverage", "category", "deductible", "rng"}
