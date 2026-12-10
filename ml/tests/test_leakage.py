from __future__ import annotations

from pathlib import Path

import pytest

from ml import leakage


def test_leakage_audit_runs_and_renders(
    synthetic_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(leakage, "SEEDS", range(2))
    monkeypatch.setattr(leakage, "BLOCKS", (1, 40))
    result = leakage.run(synthetic_csv)
    assert 0 <= result["policy_number_only_pr_auc"] <= 1
    assert set(result["closest_lookalike_is_fraud"]) == {"nearby", "random"}
    assert "this model's candidate features" in result["blocked_splits"]
    # render expects all three block sizes; fill the missing one for the rendering check
    for res in result["blocked_splits"].values():
        res["400"] = res["40"]
    doc = leakage.render(result)
    assert doc.startswith("# Leakage audit") and "{" not in doc
