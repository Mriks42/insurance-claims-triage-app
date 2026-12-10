"""Plain-English reason sentences for model features.

Templates live in the bundle's ``reasons.json``. Each feature has either a ``values``
map (one sentence per dataset value), or ``ranges`` for numbers (with optional
``missing`` text). Placeholders: {value}, {display}, {days}, {weeks}, {months}.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


class ReasonTemplates:
    def __init__(self, spec: Mapping[str, Any]):
        self.features: dict[str, Any] = dict(spec["features"])
        self.display: dict[str, dict[str, str]] = dict(spec.get("display", {}))

    def has(self, feature: str) -> bool:
        return feature in self.features

    def display_value(self, feature: str, value: Any) -> str:
        return self.display.get(feature, {}).get(str(value), str(value))

    def sentence(self, feature: str, value: Any) -> str:
        t = self.features[feature]
        missing = value is None or (isinstance(value, float) and math.isnan(value))
        if "values" in t:
            if missing:
                return str(t["missing"])
            text = t["values"].get(str(value))
            if text is None:
                text = t.get("default")
            if text is None:
                raise KeyError(f"No reason sentence for {feature}={value!r}")
            return str(text).format(value=value, display=self.display_value(feature, value))
        if "ranges" in t:
            if missing or (t.get("missing_values") and float(value) in t["missing_values"]):
                return str(t["missing"])
            x = float(value)
            for r in t["ranges"]:
                lo = r.get("min", -math.inf)
                hi = r.get("max", math.inf)
                if lo <= x < hi:
                    return str(r["text"]).format(
                        value=int(x) if x.is_integer() else x,
                        days=round(x),
                        weeks=max(1, round(x / 7)),
                        months=max(1, round(x / 30.4)),
                        display=self.display_value(feature, value),
                    )
            raise KeyError(f"No reason range for {feature}={value!r}")
        raise KeyError(f"Malformed reason template for {feature}")
