from __future__ import annotations

import pytest


@pytest.fixture
def row() -> dict:
    """A test-period row as the seed sees it: dataset fields, no label."""
    return {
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
