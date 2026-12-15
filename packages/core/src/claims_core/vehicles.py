"""How a vehicle is described to people: only what the policy record holds.

The source data records a make, a category, an age band and a price band, but no model name.
The demo therefore never invents a model or a model year: "Pontiac sedan, 3 years old". A
policy fed from a real policy system can carry a model name, and it is shown when present.
"""

from __future__ import annotations

CATEGORY = {"Sedan": "sedan", "Sport": "sports car", "Utility": "utility vehicle"}

PRICE_BAND = {
    "less than 20000": "under $20,000",
    "20000 to 29000": "$20,000 to $29,000",
    "30000 to 39000": "$30,000 to $39,000",
    "40000 to 59000": "$40,000 to $59,000",
    "60000 to 69000": "$60,000 to $69,000",
    "more than 69000": "over $69,000",
}


def age_phrase(age_band: str) -> str:
    """'3 years' -> '3 years old'; 'new' -> 'new'; 'more than 7' -> 'more than 7 years old'."""
    if age_band == "new":
        return "new"
    if age_band.startswith("more than"):
        return f"{age_band} years old"
    return f"{age_band} old"


def describe_vehicle(make: str, category: str, age_band: str, model: str | None = None) -> str:
    """'Pontiac sedan, 3 years old', or 'Honda Accord (sedan), 3 years old' with a model."""
    kind = CATEGORY.get(category, category.lower())
    name = f"{make} {model} ({kind})" if model else f"{make} {kind}"
    return f"{name}, {age_phrase(age_band)}"


def price_phrase(price_band: str) -> str:
    return PRICE_BAND.get(price_band, price_band)
