"""Tests for standardized AveryCorp AuditReport contract in chimeraAnneal."""
from __future__ import annotations

import json

from chimera_anneal import AuditReport, run_audit
from chimera_anneal.cli import main

REQUIRED_AUDIT_KEYS = {
    "package",
    "version",
    "suite",
    "stage_role",
    "status",
    "verdict",
    "metrics",
    "thresholds",
    "seed",
}


def test_audit_report_contract_and_determinism() -> None:
    rep1 = run_audit(seed=42)
    rep2 = run_audit(seed=42)
    assert isinstance(rep1, AuditReport)
    assert rep1 == rep2
    assert rep1.package == "chimera-anneal"
    assert rep1.suite == "Suite II: Scientific Identifiability & Null-Audit Suite"
    assert rep1.status == "PASS"
    assert "ABSORBING_HAZARD_VERIFIED" in rep1.verdict

    parsed = json.loads(rep1.to_json())
    assert set(parsed.keys()) == REQUIRED_AUDIT_KEYS
    assert parsed["seed"] == 42
    assert parsed["metrics"]["graze_gate_separated"] is True
    assert parsed["metrics"]["weibull_shape_k_mean_field"] >= 1.0
    assert "chimera-anneal" in rep1.summary_line()


def test_cli_audit_and_demo_json(capsys) -> None:
    rc_audit = main(["audit", "--seed", "42", "--json"])
    assert rc_audit == 0
    out_audit = json.loads(capsys.readouterr().out)
    assert set(out_audit.keys()) == REQUIRED_AUDIT_KEYS
    assert out_audit["package"] == "chimera-anneal"

    rc_demo = main(["demo", "--seed", "42", "--trials", "6", "--json"])
    assert rc_demo == 0
    out_demo = json.loads(capsys.readouterr().out)
    assert set(out_demo.keys()) == REQUIRED_AUDIT_KEYS


def test_audit_fails_closed_on_zero_ring_events(monkeypatch) -> None:
    import chimera_anneal.audit as audit_mod

    orig_fit = audit_mod.fit_weibull_survival

    def _zero_event_ring_fit(taus, events, **kwargs):
        if kwargs.get("seed") == 43:
            return orig_fit(taus, [0] * len(taus), **kwargs)
        return orig_fit(taus, events, **kwargs)

    monkeypatch.setattr(audit_mod, "fit_weibull_survival", _zero_event_ring_fit)
    rep = run_audit(seed=42, mf_trials=4, ring_trials=2)
    assert rep.status == "WARN"
    assert rep.metrics["ring_events"] == 0
    assert rep.metrics["weibull_shape_k_ring"] is None
    assert "ring collapse ensemble" in rep.verdict
    parsed = json.loads(rep.to_json())
    assert parsed["metrics"]["weibull_shape_k_ring"] is None
    assert parsed["metrics"]["ring_events"] == 0

