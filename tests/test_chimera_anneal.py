"""Deterministic test suite for chimeraAnneal (chimera-anneal v1.0.0)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from chimera_anneal import (
    NonlocalRingSubstrate,
    ReducedTwoPopFlow,
    TwoPopMeanField,
    __version__,
    detect_chimera_collapse,
    fit_finite_size_scaling,
    fit_weibull_survival,
    hold_time_hysteresis_gate,
    instantaneous_hazard_rate,
    kaplan_meier_estimator,
    local_curvature_threshold_gate,
    make_pcg64_rng,
)
from chimera_anneal.cli import main as cli_main


def test_version_and_pcg64_determinism() -> None:
    assert __version__ == "1.0.0"
    rng_a = make_pcg64_rng(100015)
    rng_b = make_pcg64_rng(100015)
    assert isinstance(rng_a.bit_generator, np.random.PCG64)
    np.testing.assert_array_equal(rng_a.normal(size=32), rng_b.normal(size=32))


def test_twopop_meanfield_determinism_and_rk4_dop853_agreement() -> None:
    eng = TwoPopMeanField(n_per_pop=16, p=0.75, q=0.25, beta=0.05)
    assert math.isclose(eng.A, 0.5, rel_tol=1e-12)
    assert math.isclose(eng.alpha, 0.5 * math.pi - 0.05, rel_tol=1e-12)

    traj1 = eng.integrate(seed=100015, t_max=25.0, dt=0.02, decimate=5, method="rk4")
    traj2 = eng.integrate(seed=100015, t_max=25.0, dt=0.02, decimate=5, method="rk4")
    np.testing.assert_array_equal(traj1.R1, traj2.R1)
    np.testing.assert_array_equal(traj1.R2, traj2.R2)
    np.testing.assert_array_equal(traj1.theta_final, traj2.theta_final)

    traj_dop = eng.integrate(seed=100015, t_max=25.0, dt=0.02, decimate=5, method="dop853")
    np.testing.assert_allclose(traj1.R1, traj_dop.R1, atol=2e-4)
    np.testing.assert_allclose(traj1.R2, traj_dop.R2, atol=2e-4)


def test_nonlocal_ring_tophat_and_cosine_determinism() -> None:
    ring_th = NonlocalRingSubstrate(
        n_oscillators=48, kernel="tophat", coupling_radius=0.15, beta=0.12, use_numba=False
    )
    assert math.isclose(float(np.sum(ring_th.kernel_weights)), 1.0, rel_tol=1e-12)
    r1 = ring_th.integrate(seed=20260609, t_max=20.0, dt=0.05, decimate=5, stop_eps=None)
    r2 = ring_th.integrate(seed=20260609, t_max=20.0, dt=0.05, decimate=5, stop_eps=None)
    np.testing.assert_array_equal(r1.rho_std, r2.rho_std)
    np.testing.assert_array_equal(r1.theta_final, r2.theta_final)

    r_dop = ring_th.integrate(seed=20260609, t_max=20.0, dt=0.05, decimate=5, method="dop853")
    np.testing.assert_allclose(r1.rho_mean, r_dop.rho_mean, atol=2e-3)

    # Cosine kernel check + chimera curvature gate
    ring_cos = NonlocalRingSubstrate(
        n_oscillators=64, kernel="cosine", cosine_amplitude=0.995, beta=0.18
    )
    assert math.isclose(float(np.sum(ring_cos.kernel_weights)), 1.0, rel_tol=1e-12)
    rc = ring_cos.integrate(seed=20260609, t_max=15.0, dt=0.05, decimate=5, stop_eps=None)
    gate = local_curvature_threshold_gate(rc.theta_final)
    assert 0.0 <= float(gate["g0"]) <= 1.0


def test_reduced_twopop_flow_manifold_restriction_and_bifurcations() -> None:
    flow = ReducedTwoPopFlow(A=0.35, beta=0.05)
    r_test, psi_test = 0.62, -0.18
    rhs2 = flow.rhs_2d((r_test, psi_test))
    rhs3 = flow.rhs_3d((1.0, r_test, psi_test))
    # On rho1 == 1, drho1/dt == 0 and (drho2/dt, dpsi/dt) == rhs_2d identically
    assert abs(rhs3[0]) < 1e-15
    np.testing.assert_allclose(rhs3[1:], rhs2, atol=1e-13)
    assert flow.transverse_rate(r_test, psi_test) < 0.0

    sn = ReducedTwoPopFlow.locate_saddle_node(0.05)["A_SN"]
    hopf = ReducedTwoPopFlow.locate_hopf(0.05)
    ahc = ReducedTwoPopFlow.locate_homoclinic(0.05, t_max=3000.0, tol=2e-3)
    # Abrams et al. (2008) ordering at beta=0.05: A_SN (~0.0948) < A_Hopf (~0.270) < A_hc (~0.410) < 0.5
    assert 0.08 < sn < hopf < ahc < 0.45

    post_hc = ReducedTwoPopFlow(A=0.5, beta=0.05).integrate_3d((0.998, 0.45, 0.1), t_max=150.0)
    assert post_hc["captured"] is True
    assert post_hc["t_capture"] is not None and float(post_hc["t_capture"]) < 150.0


def test_graze_vs_absorption_separation() -> None:
    # Construct a breathing order-parameter trace with two self-healing grazes (>= 5s above 0.85
    # followed by recovery dips below 0.80) before irreversible absorption at t = 150s.
    t = np.linspace(0.0, 220.0, 2201)
    r1 = np.full_like(t, 0.995)
    r2 = np.full_like(t, 0.55)
    # Graze 1: [30, 37]s -> recovers to 0.45
    r2[(t >= 30.0) & (t <= 37.0)] = 0.90
    # Graze 2: [85, 92]s -> recovers to 0.50
    r2[(t >= 85.0) & (t <= 92.0)] = 0.91
    # True absorption: [150, 220]s -> stays at 0.99
    r2[t >= 150.0] = 0.99

    det = detect_chimera_collapse(
        t=t,
        R1=r1,
        R2=r2,
        sync_threshold=0.85,
        hold_time=5.0,
        recovery_threshold=0.80,
        recovery_hold=5.0,
        verification_horizon=100.0,
    )
    assert det.event_graze == 1
    assert math.isclose(det.t_graze, 30.0, abs_tol=0.2)
    assert det.n_grazes == 2
    assert det.event_abs == 1
    assert math.isclose(det.t_abs, 150.0, abs_tol=0.2)
    assert math.isclose(det.overtrigger_fraction, 2.0 / 3.0, rel_tol=1e-6)

    # Also verify real dynamical graze-vs-absorption separation on seed=100015 (Anneal Fig. 1a)
    eng = TwoPopMeanField(n_per_pop=16, A=0.5, beta=0.05)
    real_traj = eng.integrate(seed=100015, t_max=260.0, dt=0.05, decimate=4)
    real_det = detect_chimera_collapse(real_traj)
    assert real_det.t_abs >= real_det.t_graze

    # Late self-healing graze recovering just before t_max (< recovery_hold remaining)
    t_late = np.linspace(0.0, 100.0, 1001)
    sig_late = np.full_like(t_late, 0.50)
    sig_late[(t_late >= 90.0) & (t_late <= 96.0)] = 0.92
    gate_late = hold_time_hysteresis_gate(
        t_late,
        sig_late,
        enter_threshold=0.85,
        enter_hold=5.0,
        recovery_threshold=0.80,
        recovery_hold=5.0,
        verification_horizon=120.0,
    )
    assert gate_late["event_graze"] == 1
    assert gate_late["event_abs"] == 0
    assert gate_late["t_abs"] == 100.0
    assert gate_late["n_grazes"] == 1
    assert gate_late["graze_times"] == (90.0,)

    # Late crossing remaining in hysteresis dead-zone stays right-censored
    sig_dead = np.full_like(t_late, 0.50)
    sig_dead[(t_late >= 90.0) & (t_late <= 96.0)] = 0.92
    sig_dead[t_late > 96.0] = 0.82
    gate_dead = hold_time_hysteresis_gate(
        t_late, sig_dead, enter_threshold=0.85, enter_hold=5.0,
        recovery_threshold=0.80, recovery_hold=5.0, verification_horizon=120.0,
    )
    assert gate_dead["event_abs"] == 0

    # Early-stopped trace still continuously synchronized at t_max is absorption
    sig_early_abs = np.full_like(t_late, 0.50)
    sig_early_abs[t_late >= 90.0] = 0.92
    gate_early_abs = hold_time_hysteresis_gate(
        t_late, sig_early_abs, enter_threshold=0.85, enter_hold=5.0,
        recovery_threshold=0.80, recovery_hold=5.0, verification_horizon=120.0,
    )
    assert gate_early_abs["event_abs"] == 1
    assert gate_early_abs["t_abs"] == 90.0

    # Crossing unrecovered across full verification_horizon is absorption even if tail dips later
    t_long = np.linspace(0.0, 200.0, 2001)
    sig_long = np.full_like(t_long, 0.50)
    sig_long[(t_long >= 10.0) & (t_long < 195.0)] = 0.92
    gate_long = hold_time_hysteresis_gate(
        t_long, sig_long, enter_threshold=0.85, enter_hold=5.0,
        recovery_threshold=0.80, recovery_hold=5.0, verification_horizon=120.0,
    )
    assert gate_long["event_abs"] == 1
    assert gate_long["t_abs"] == 10.0

    # Early collapse (0 < t_abs <= burn_in) must use pre-collapse tt < t_end samples
    t_early = np.linspace(0.0, 20.0, 11)
    r1_early = np.ones_like(t_early)
    r2_early = np.array([0.5, 0.5, 0.5, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])
    g0_early = np.array([0.4, 0.4, 0.4, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
    det_early = detect_chimera_collapse(
        t=t_early, R1=r1_early, R2=r2_early, g0=g0_early, hold_time=4.0, burn_in=10.0
    )
    assert det_early.event_abs == 1
    assert det_early.t_abs == 6.0
    assert det_early.mean_chimera_coherence == pytest.approx(0.50)
    assert det_early.mean_curvature_g0 == pytest.approx(0.40)

    # Ring early collapse uses pre-collapse tt < t_end samples
    rs_early = np.array([0.25, 0.25, 0.25, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    det_ring_early = detect_chimera_collapse(
        t=t_early, rho_std=rs_early, g0=g0_early, hold_time=4.0, burn_in=10.0
    )
    assert det_ring_early.event_abs == 1
    assert det_ring_early.t_abs == 6.0
    assert det_ring_early.mean_chimera_coherence == pytest.approx(0.25)
    assert det_ring_early.mean_curvature_g0 == pytest.approx(0.40)

    # Immediate collapse at t_abs == t[0] still falls back cleanly without NaN
    det_imm = detect_chimera_collapse(
        t=t_early,
        R1=r1_early,
        R2=np.full_like(t_early, 0.95),
        g0=np.full_like(t_early, 0.99),
        hold_time=4.0,
        burn_in=10.0,
    )
    assert det_imm.event_abs == 1
    assert det_imm.t_abs == 0.0
    assert math.isfinite(det_imm.mean_chimera_coherence)
    assert math.isfinite(det_imm.mean_curvature_g0)

    # Python list/sequence g0 works in both mean-field and ring branches; mismatched shape raises ValueError
    det_list_mf = detect_chimera_collapse(
        t=t_early.tolist(),
        R1=r1_early.tolist(),
        R2=r2_early.tolist(),
        g0=g0_early.tolist(),
        hold_time=4.0,
        burn_in=10.0,
    )
    assert det_list_mf.mean_curvature_g0 == pytest.approx(0.40)
    det_list_ring = detect_chimera_collapse(
        t=t_early.tolist(),
        rho_std=rs_early.tolist(),
        g0=g0_early.tolist(),
        hold_time=4.0,
        burn_in=10.0,
    )
    assert det_list_ring.mean_curvature_g0 == pytest.approx(0.40)
    with pytest.raises(ValueError, match="g0 shape"):
        detect_chimera_collapse(
            t=t_early.tolist(),
            R1=r1_early.tolist(),
            R2=r2_early.tolist(),
            g0=g0_early[:-1].tolist(),
        )
    with pytest.raises(ValueError, match="g0 shape"):
        detect_chimera_collapse(
            t=t_early.tolist(),
            rho_std=rs_early.tolist(),
            g0=g0_early[:-1].tolist(),
        )


def test_weibull_aging_recovery_km_and_scaling() -> None:
    rng = make_pcg64_rng(424242)
    k_true = 2.4
    lam_true = 80.0
    samples = lam_true * rng.weibull(k_true, size=400)
    t_cap = 140.0
    events = (samples <= t_cap).astype(int)
    observed = np.minimum(samples, t_cap)

    wf = fit_weibull_survival(observed, events, n_boot=150, seed=424242)
    assert wf.aging_detected is True
    assert wf.shape_ci95[0] > 1.8
    assert abs(wf.shape_k - k_true) < 0.25
    assert abs(wf.scale_lambda - lam_true) < 8.0
    assert wf.lrt_pvalue < 1e-12

    # Memoryless exponential (k = 1) control should NOT falsely claim k > 1 aging
    exp_samples = rng.exponential(scale=50.0, size=400)
    exp_ev = (exp_samples <= 120.0).astype(int)
    exp_obs = np.minimum(exp_samples, 120.0)
    wf_exp = fit_weibull_survival(exp_obs, exp_ev, n_boot=100, seed=424242)
    assert wf_exp.shape_ci95[0] <= 1.15 <= wf_exp.shape_ci95[1] or abs(wf_exp.shape_k - 1.0) < 0.15

    km = kaplan_meier_estimator(observed, events)
    assert len(km.times) > 50
    assert np.all(np.diff(km.survival) <= 1e-12)
    assert 40.0 < km.median_lifetime < 95.0

    haz = instantaneous_hazard_rate(observed, events)
    assert float(haz["spearman_rho_time"]) > 0.7

    # Finite-size power-law scaling recovery: tau(N) = 5.0 * N^1.5
    n_sizes = [16, 32, 64, 128]
    by_n = {
        n: (5.0 * (n ** 1.5)) * rng.weibull(2.2, size=80)
        for n in n_sizes
    }
    sc = fit_finite_size_scaling(n_sizes, by_n, n_boot=200, seed=99)
    assert abs(sc.power_law_gamma - 1.5) < 0.12
    assert sc.power_law_gamma_ci95[0] < 1.5 < sc.power_law_gamma_ci95[1]


def test_cli_demo_and_benchmark(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_demo = cli_main(["demo", "--trials", "4", "--seed", "20260609"])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "chimera-anneal v1.0.0" in out_demo
    assert "TwoPopMeanField" in out_demo
    assert "NonlocalRing" in out_demo

    json_path = tmp_path / "bench.json"
    rc_bench = cli_main(
        [
            "benchmark",
            "--n-sizes",
            "16,32",
            "--trials",
            "5",
            "--t-max",
            "80.0",
            "--json-out",
            str(json_path),
        ]
    )
    assert rc_bench == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_sizes"] == [16, 32]
    assert "mean_field" in payload and "nonlocal_ring" in payload


def test_survival_and_hazard_reject_invalid_inputs() -> None:
    """Verify issue #10: NaN/Inf lifetimes and non-positive/non-finite bandwidths raise ValueError."""
    for bad_tau in (
        [10.0, float("nan"), 30.0, 40.0],
        [10.0, float("inf"), 30.0, 40.0],
        [10.0, float("-inf"), 30.0, 40.0],
    ):
        with pytest.raises(ValueError, match="finite"):
            kaplan_meier_estimator(bad_tau, [1, 1, 1, 1])
        with pytest.raises(ValueError, match="finite"):
            fit_weibull_survival(bad_tau, [1, 1, 1, 1], n_boot=50, seed=0)

    for bad_bw in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="bandwidth"):
            instantaneous_hazard_rate([10.0, 20.0, 30.0, 40.0], [1, 1, 1, 1], bandwidth=bad_bw)
        with pytest.raises(ValueError, match="bandwidth"):
            instantaneous_hazard_rate([10.0, 20.0, 30.0, 40.0], [0, 0, 0, 0], bandwidth=bad_bw)


def test_instantaneous_hazard_boundary_renormalization() -> None:
    """Verify issue #2: Epanechnikov kernel hazard renormalizes at [0, t_max] boundaries."""
    rate = 0.01
    t_censor = 150.0
    n = 1000
    probs = (np.arange(n, dtype=np.float64) + 0.5) / n
    raw = -np.log(1.0 - probs) / rate
    events = (raw <= t_censor).astype(np.int64)
    obs = np.minimum(raw, t_censor)

    haz = instantaneous_hazard_rate(obs, events)
    hk = np.asarray(haz["kernel_hazard"], dtype=np.float64)
    assert np.all(np.isfinite(hk))
    assert abs(float(hk[0]) - rate) < 0.002
    assert abs(float(hk[-1]) - rate) < 0.002
    assert abs(float(np.median(hk)) - rate) < 0.0015

    outside = instantaneous_hazard_rate(obs, events, grid=np.array([5000.0]))
    assert np.all(np.isfinite(outside["kernel_hazard"]))
    assert float(outside["kernel_hazard"][0]) == 0.0


def test_finite_size_scaling_rejects_fully_censored_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify issue #3: 0-event right-censored sizes raise ValueError and <2-event draws are skipped."""
    from chimera_anneal import hazard as hazard_mod

    n_sizes = [16, 32, 64]
    lifetimes = {
        16: np.full(10, 50.0),
        32: np.full(10, 120.0),
        64: np.full(10, 200.0),
    }
    events = {
        16: np.ones(10, dtype=np.int64),
        32: np.ones(10, dtype=np.int64),
        64: np.zeros(10, dtype=np.int64),
    }
    with pytest.raises(ValueError, match="0 uncensored events"):
        fit_finite_size_scaling(n_sizes, lifetimes, events, n_boot=50, seed=7)

    # Size with only 2 uncensored events at t < t_max=200: any bootstrap draw with <2 events
    # must be skipped rather than substituting median(tb) = t_max.
    lifetimes_sparse = {
        16: np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        32: np.array([40.0, 60.0, 200.0, 200.0, 200.0, 200.0]),
    }
    events_sparse = {
        16: np.array([1, 1, 1, 1, 1, 1], dtype=np.int64),
        32: np.array([1, 1, 0, 0, 0, 0], dtype=np.int64),
    }
    fit_sparse = fit_finite_size_scaling([16, 32], lifetimes_sparse, events_sparse, n_boot=80, seed=7)
    assert math.isfinite(fit_sparse.power_law_gamma)
    assert math.isfinite(fit_sparse.exponential_kappa)
    assert fit_sparse.characteristic_tau[1] > 200.0
    assert fit_sparse.power_law_gamma_ci95[0] > 0.0

    # Non-finite Weibull scale from fit_weibull_survival must also raise ValueError
    real_fit = hazard_mod.fit_weibull_survival

    def _inf_scale(*args, **kwargs):  # type: ignore[no-untyped-def]
        res = real_fit(*args, **kwargs)
        return type(res)(**{**res.__dict__, "scale_lambda": float("inf")})

    monkeypatch.setattr(hazard_mod, "fit_weibull_survival", _inf_scale)
    with pytest.raises(ValueError, match="non-finite"):
        fit_finite_size_scaling([16, 32], lifetimes_sparse, events_sparse, n_boot=0)


def test_cli_demo_reports_ring_graze_and_overtrigger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify issue #5: NonlocalRing demo rows use real tau_graze and overtrigger_fraction."""
    from chimera_anneal import cli as cli_mod

    ring_res = cli_mod._run_ring_ensemble([32], trials=2, base_seed=20260609, t_max=40.0, beta=0.135)
    assert "taus_graze" in ring_res and "overtrigger_by_n" in ring_res
    assert len(ring_res["taus_graze"][32]) == 2  # type: ignore[index]
    assert 0.0 <= ring_res["overtrigger_by_n"][32] <= 1.0  # type: ignore[index]

    def _fake_mf(n_sizes, trials, *, base_seed, t_max, A=0.5, beta=0.05):  # type: ignore[no-untyped-def]
        return {
            "taus_abs": {n: [50.0, 60.0] for n in n_sizes},
            "evs_abs": {n: [1, 1] for n in n_sizes},
            "taus_graze": {n: [12.0, 14.0] for n in n_sizes},
            "overtrigger_by_n": {n: 0.25 for n in n_sizes},
            "scaling": None,
        }

    def _fake_ring(n_sizes, trials, *, base_seed, t_max, beta=0.132, coupling_radius=0.15):  # type: ignore[no-untyped-def]
        return {
            "taus_abs": {n: [100.0, 110.0] for n in n_sizes},
            "evs_abs": {n: [1, 1] for n in n_sizes},
            "taus_graze": {n: [15.5, 19.5] for n in n_sizes},
            "overtrigger_by_n": {n: 0.375 for n in n_sizes},
            "scaling": None,
        }

    monkeypatch.setattr(cli_mod, "ReducedTwoPopFlow", type("_F", (), {
        "locate_saddle_node": staticmethod(lambda beta: {"A_SN": 0.1}),
        "locate_hopf": staticmethod(lambda beta: 0.2),
        "locate_homoclinic": staticmethod(lambda beta, t_max=3000.0, tol=2e-3: 0.3),
    }))
    monkeypatch.setattr(cli_mod, "_run_meanfield_ensemble", _fake_mf)
    monkeypatch.setattr(cli_mod, "_run_ring_ensemble", _fake_ring)

    assert cli_main(["demo", "--trials", "2", "--seed", "20260609"]) == 0
    ring_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NonlocalRing")]
    assert len(ring_lines) == 3
    for ln in ring_lines:
        cols = ln.split()
        assert cols[3] == "17.5"
        assert cols[3] != cols[4]
        assert cols[-1] == "37.5%"


def test_reduced_twopop_flow_small_beta_and_branch_selection() -> None:
    """Verify issue #6: composite psi grid resolves O(beta^3) spiral and branch matches det(J)."""
    sn_01 = ReducedTwoPopFlow.locate_saddle_node(0.01)
    assert 0.015 < sn_01["A_SN"] < 0.025
    hopf_01 = ReducedTwoPopFlow.locate_hopf(0.01)
    assert 0.25 < hopf_01 < 0.285

    flow_05 = ReducedTwoPopFlow(A=0.80, beta=0.05)
    fp_stable_05 = ReducedTwoPopFlow.get_stationary_chimera(0.80, 0.05, branch="stable")
    fp_saddle_05 = ReducedTwoPopFlow.get_stationary_chimera(0.80, 0.05, branch="saddle")
    assert fp_stable_05 is not None and float(fp_stable_05["det"]) > 0.0
    assert fp_saddle_05 is not None and float(fp_saddle_05["det"]) < 0.0
    assert float(np.linalg.norm(flow_05.rhs_2d((float(fp_stable_05["r"]), float(fp_stable_05["psi"]))))) < 1e-10
    assert float(np.linalg.norm(flow_05.rhs_2d((float(fp_saddle_05["r"]), float(fp_saddle_05["psi"]))))) < 1e-10

    # At beta=0.15, A=0.80 lies past the saddle-node fold; only the spiral exists
    assert ReducedTwoPopFlow.get_stationary_chimera(0.80, 0.15, branch="saddle") is None
    fp_spiral_15 = ReducedTwoPopFlow.get_stationary_chimera(0.80, 0.15, branch="stable")
    assert fp_spiral_15 is not None and float(fp_spiral_15["det"]) > 0.0

    # At beta=0.15, A=0.74, the saddle lies past -1.45 and must still be found
    fp_saddle_15 = ReducedTwoPopFlow.get_stationary_chimera(0.74, 0.15, branch="saddle")
    assert fp_saddle_15 is not None and float(fp_saddle_15["det"]) < 0.0

    with pytest.raises(ValueError, match="branch"):
        ReducedTwoPopFlow.get_stationary_chimera(0.50, 0.05, branch="invalid")  # type: ignore[arg-type]


def test_finite_size_scaling_nan_ci_and_size_validation() -> None:
    """Verify issue #9: n_boot < 10 emits NaN CIs and duplicate/non-positive n_sizes raise ValueError."""
    rng = make_pcg64_rng(12345)
    by_n = {
        32: 50.0 * rng.weibull(2.0, size=40),
        64: 55.0 * rng.weibull(2.0, size=40),
    }
    fit_noboot = fit_finite_size_scaling([32, 64], by_n, n_boot=0, seed=1)
    assert math.isnan(fit_noboot.power_law_gamma_ci95[0])
    assert math.isnan(fit_noboot.power_law_gamma_ci95[1])
    assert math.isnan(fit_noboot.exponential_kappa_ci95[0])
    assert math.isnan(fit_noboot.exponential_kappa_ci95[1])
    # When 0.08 <= |gamma_hat| < 0.15 and CI is NaN, must NOT claim plateau via NaN check
    if 0.08 <= abs(fit_noboot.power_law_gamma) < 0.15:
        assert fit_noboot.preferred_scaling != "size-invariant plateau"

    # Controlled gamma_hat in [0.08, 0.15) with n_boot=0 must not classify as plateau
    by_n_mild = {
        16: np.full(10, 10.0),
        32: np.full(10, 10.0 * (2.0 ** 0.12)),
    }
    fit_mild = fit_finite_size_scaling([16, 32], by_n_mild, n_boot=0, seed=1)
    assert 0.11 < fit_mild.power_law_gamma < 0.13
    assert math.isnan(fit_mild.power_law_gamma_ci95[0])
    assert fit_mild.preferred_scaling == "power-law"

    with pytest.raises(ValueError, match="without duplicates"):
        fit_finite_size_scaling([32, 32], by_n, n_boot=10)
    with pytest.raises(ValueError, match="without duplicates"):
        fit_finite_size_scaling([32, 32, 64], by_n, n_boot=10)
    with pytest.raises(ValueError, match="positive"):
        fit_finite_size_scaling([0, 32], {0: by_n[32], 32: by_n[32]}, n_boot=10)
    with pytest.raises(ValueError, match="positive"):
        fit_finite_size_scaling([-16, 32], {-16: by_n[32], 32: by_n[32]}, n_boot=10)

