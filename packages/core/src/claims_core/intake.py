"""Turn a newly filed claim (policy record + intake answers) into dataset-format model inputs.

Every input is derived from the policy record or the claim intake, and its source is recorded.
There are no silent defaults: the only special case is "who caused the accident: not sure",
which is scored as policyholder at fault (the cautious choice) and marked provisional.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from claims_core.enums import Fault
from claims_core.models import Policy


def _days_band(days: int | None, claim: bool = False) -> str:
    if days is None or days < 1:
        return "none"
    if days <= 7:
        return "1 to 7"
    if days <= 15:
        return "8 to 15"
    if days <= 30:
        return "15 to 30"
    return "more than 30"


def vehicle_age_band(vehicle_year: int, accident: dt.date) -> str:
    age = accident.year - vehicle_year
    if age <= 1:
        return "new"
    if age >= 8:
        return "more than 7"
    return f"{age} years"


def past_claims_band(n: int) -> str:
    return "none" if n == 0 else "1" if n == 1 else "2 to 4" if n <= 4 else "more than 4"


def cars_band(n: int) -> str:
    return (
        "1 vehicle"
        if n <= 1
        else "2 vehicles"
        if n == 2
        else "3 to 4"
        if n <= 4
        else "5 to 8"
        if n <= 8
        else "more than 8"
    )


def address_band(changed_on: dt.date | None, filed: dt.date) -> str:
    if changed_on is None:
        return "no change"
    days = (filed - changed_on).days
    if days < 183:
        return "under 6 months"
    if days <= 365:
        return "1 year"
    if days <= 3 * 365:
        return "2 to 3 years"
    return "4 to 8 years"


def model_inputs(
    policy: Policy,
    *,
    accident_date: dt.date,
    filed_at: dt.datetime,
    accident_area: str,
    fault: Fault,
    police_report_filed: bool,
    witness_present: bool,
    earlier_claims_on_policy: int = 0,
) -> tuple[dict[str, Any], dict[str, str]]:
    filed = filed_at.date()
    start = policy.start_date
    features: dict[str, Any] = {
        "Fault": "Third Party" if fault == Fault.THIRD_PARTY else "Policy Holder",
        "BasePolicy": policy.coverage,
        "VehicleCategory": policy.vehicle_category,
        "VehiclePrice": policy.vehicle_price_band,
        "Make": policy.vehicle_make,
        "AgeOfVehicle": vehicle_age_band(policy.vehicle_year, accident_date),
        "Deductible": policy.deductible,
        "Days_Policy_Accident": _days_band((accident_date - start).days if start else None),
        "Days_Policy_Claim": _days_band((filed - start).days if start else None),
        "PastNumberOfClaims": past_claims_band(policy.past_claims_count + earlier_claims_on_policy),
        "AddressChange_Claim": address_band(policy.address_changed_on, filed),
        "NumberOfCars": cars_band(policy.number_of_cars),
        "AgentType": policy.agent_type,
        "PoliceReportFiled": "Yes" if police_report_filed else "No",
        "WitnessPresent": "Yes" if witness_present else "No",
        "AccidentArea": "Rural" if accident_area.lower() == "rural" else "Urban",
        "claim_gap_days": max(0, (filed - accident_date).days),
    }
    sources = {
        "Fault": "claim intake"
        + (
            " (not sure: scored as policyholder at fault, provisional)"
            if fault == Fault.UNKNOWN
            else ""
        ),
        "BasePolicy": "policy record",
        "VehicleCategory": "policy record",
        "VehiclePrice": "policy record",
        "Make": "policy record",
        "AgeOfVehicle": "policy record (vehicle year) and accident date",
        "Deductible": "policy record",
        "Days_Policy_Accident": "policy start date and accident date",
        "Days_Policy_Claim": "policy start date and filing date",
        "PastNumberOfClaims": "policy record (claims history)",
        "AddressChange_Claim": "policy record (address change date)",
        "NumberOfCars": "policy record",
        "AgentType": "policy record",
        "PoliceReportFiled": "claim intake",
        "WitnessPresent": "claim intake",
        "AccidentArea": "claim intake",
        "claim_gap_days": "accident date and filing date",
    }
    return features, sources
