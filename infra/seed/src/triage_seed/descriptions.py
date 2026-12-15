"""Incident descriptions for seeded claims: Claude from the claim's fields ONLY, or a template.

`DescriptionInput` is an explicit allow-list (extra fields are rejected), and this module never
imports anything that knows about the fraud label. Tests check that the same fields always give
the same prompt, whatever the claim's outcome. Results are cached by prompt hash so reseeds are
reproducible and don't call the API again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from claims_core.llm import complete
from claims_core.settings import Settings
from claims_core.vehicles import describe_vehicle
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)
PROMPT_VERSION = "desc-v2"  # v2: the vehicle as recorded, no model name or year

SYSTEM = (
    "You write short incident descriptions for a car insurance claims system. Write 2 or 3 plain "
    "sentences in the neutral voice of an intake agent summarising what the claimant reported. Use only "
    "the facts given. Describe the vehicle exactly as given: never add a model name or a model year. Do "
    "not invent injuries, people's names, exact times, street names, damage amounts, or anything about "
    "suspicion, fraud or investigation. No markdown, no lists, no preamble: output only "
    "the description."
)


class DescriptionInput(BaseModel):
    """Everything the description may be based on. Nothing else is allowed in."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accident_area: str  # urban / rural
    city: str
    state: str
    accident_weekday: str
    fault: str  # policy_holder / third_party
    police_report_filed: bool
    witness_present: bool
    vehicle_make: str
    vehicle_category: str  # Sedan / Sport / Utility
    vehicle_age_band: str  # "new", "3 years", "more than 7"
    coverage: str


def _vehicle(d: DescriptionInput) -> str:
    return describe_vehicle(d.vehicle_make, d.vehicle_category, d.vehicle_age_band)


def build_prompt(d: DescriptionInput) -> str:
    fault = "the policyholder (our customer)" if d.fault == "policy_holder" else "the other driver"
    return "\n".join(
        [
            "Claim facts:",
            f"- Where: an {d.accident_area} area in {d.city}, {d.state}",
            f"- Day of the accident: {d.accident_weekday}",
            f"- At fault according to the report: {fault}",
            f"- Police report filed: {'yes' if d.police_report_filed else 'no'}",
            f"- Independent witness: {'yes' if d.witness_present else 'no'}",
            f"- Vehicle: {_vehicle(d)}",
            f"- Policy cover: {d.coverage.lower()}",
            "",
            "Write the description.",
        ]
    )


def prompt_key(d: DescriptionInput, model: str) -> str:
    raw = json.dumps([PROMPT_VERSION, model, SYSTEM, build_prompt(d)])
    return hashlib.sha256(raw.encode()).hexdigest()


def template_description(d: DescriptionInput) -> str:
    """Deterministic fallback, varied by a hash of the inputs."""
    h = int(hashlib.sha256(d.model_dump_json().encode()).hexdigest(), 16)
    vehicle = _vehicle(d)
    place = f"in {d.city}, {d.state}"
    openers = [
        f"The claimant reports a collision involving their {vehicle} {place} on a {d.accident_weekday}.",
        f"On a {d.accident_weekday}, the claimant's {vehicle} was involved in an accident {place}.",
        f"The claimant states their {vehicle} was damaged in a crash {place} on a {d.accident_weekday}.",
    ]
    fault = (
        [
            "The claimant accepts that they caused the accident.",
            "According to the report, the claimant was at fault.",
        ]
        if d.fault == "policy_holder"
        else [
            "The claimant says the other driver caused the accident.",
            "According to the report, the other driver was at fault.",
        ]
    )
    police = "A police report was filed" if d.police_report_filed else "No police report was filed"
    witness = (
        "an independent witness was present."
        if d.witness_present
        else "no independent witness was present."
    )
    return " ".join([openers[h % 3], fault[(h // 3) % 2], f"{police}, and {witness}"])


class DescriptionCache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.entries: dict[str, dict[str, str]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.entries[e["key"]] = e

    def get(self, key: str) -> dict[str, str] | None:
        return self.entries.get(key)

    def put(self, key: str, text: str, generated_by: str) -> None:
        e = {"key": key, "text": text, "generated_by": generated_by}
        with self._lock:
            self.entries[key] = e
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as fh:
                fh.write(json.dumps(e) + "\n")


def generate_descriptions(
    inputs: Sequence[DescriptionInput], settings: Settings
) -> list[tuple[str, str]]:
    """Return (text, generated_by) per input, in order. LLM results are cached; templates are not."""
    if not settings.llm_enabled:
        reason = "template:provider" if settings.llm_provider != "anthropic" else "template:no-key"
        log.info("Descriptions from templates (%s)", reason)
        return [(template_description(d), reason) for d in inputs]
    cache = DescriptionCache(Path(settings.seed_cache_dir) / "descriptions.jsonl")
    out: list[tuple[str, str] | None] = [None] * len(inputs)
    todo = []
    for i, d in enumerate(inputs):
        hit = cache.get(prompt_key(d, settings.llm_model))
        if hit:
            out[i] = (hit["text"], hit["generated_by"])
        else:
            todo.append(i)
    log.info(
        "Descriptions: %d cached, %d to generate with %s",
        len(inputs) - len(todo),
        len(todo),
        settings.llm_model,
    )

    def work(i: int) -> tuple[int, str, str]:
        d = inputs[i]
        r = complete(SYSTEM, build_prompt(d), effort="low", max_tokens=2000, settings=settings)
        if r.text is None:
            return i, template_description(d), r.generated_by
        cache.put(prompt_key(d, settings.llm_model), r.text, r.generated_by)
        return i, r.text, r.generated_by

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, settings.llm_concurrency)) as pool:
        for i, text, by in pool.map(work, todo):
            out[i] = (text, by)
            done += 1
            if done % 200 == 0:
                log.info("  %d / %d descriptions generated", done, len(todo))
    return [o for o in out if o is not None]
