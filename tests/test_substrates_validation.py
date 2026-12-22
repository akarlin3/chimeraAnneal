"""Regression tests for issue #13: ring backend label, horizon validation, dop853 early stop."""
from __future__ import annotations

import inspect
import json
import warnings

import numpy as np
import pytest

from chimera_anneal import HAS_NUMBA, NonlocalRingSubstrate, TwoPopMeanField


def _ring(kernel: str = "tophat", *, use_numba: bool = False) -> NonlocalRingSubstrate:
    return NonlocalRingSubstrate(16, kernel=kernel, beta=0.145, use_numba=use_numba)


def test_ring_backend_label_matches_kernel_path() -> None:
    theta0 = np.zeros(16)
    tophat = _ring("tophat")
    assert tophat.integrate(theta0=theta0, t_max=1.0, stop_eps=None).backend == "scipy-uniform"
    assert tophat.integrate(theta0=theta0, t_max=1.0, method="dop853").backend == "scipy-uniform-dop853"
    cosine = _ring("cosine")
    assert cosine.integrate(theta0=theta0, t_max=1.0, stop_eps=None).backend == "numpy-fft"
    assert cosine.integrate(theta0=theta0, t_max=1.0, method="dop853").backend == "numpy-fft-dop853"


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_ring_backend_label_numba_unchanged() -> None:
    ring = _ring("tophat", use_numba=True)
    assert ring.integrate(theta0=np.zeros(16), t_max=1.0, stop_eps=None).backend == "numba"


@pytest.mark.parametrize("method", ["rk4", "dop853"])
@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_integrate_rejects_non_positive_or_non_finite_t_max(method: str, bad: float) -> None:
    with pytest.raises(ValueError, match="t_max"):
        TwoPopMeanField(8).integrate(t_max=bad, dt=0.05, method=method)
    with pytest.raises(ValueError, match="t_max"):
        _ring().integrate(theta0=np.zeros(16), t_max=bad, dt=0.05, method=method)


@pytest.mark.parametrize("method", ["rk4", "dop853"])
@pytest.mark.parametrize("bad", [0.0, -0.05, float("nan"), float("inf")])
def test_integrate_rejects_non_positive_or_non_finite_dt(method: str, bad: float) -> None:
    with pytest.raises(ValueError, match="dt"):
        TwoPopMeanField(8).integrate(t_max=1.0, dt=bad, method=method)
    with pytest.raises(ValueError, match="dt"):
        _ring().integrate(theta0=np.zeros(16), t_max=1.0, dt=bad, method=method)


def test_issue_repro_negative_horizon_no_longer_returns_one_step() -> None:
    with pytest.raises(ValueError, match="t_max"):
        TwoPopMeanField(8).integrate(t_max=-5.0, dt=0.05)


def _early_stop_warnings(records: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in records if "rk4-only" in str(w.message)]


def test_ring_dop853_default_and_rk4_paths_are_warning_free() -> None:
    ring = _ring()
    theta0 = np.zeros(16)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ring.integrate(theta0=theta0, t_max=1.0, method="dop853")
        ring.integrate(theta0=theta0, t_max=1.0, method="dop853", stop_eps=None, dt_hold=10.0)
        ring.integrate(theta0=theta0, t_max=1.0, method="rk4", stop_eps=0.03, dt_hold=10.0)
    assert _early_stop_warnings(rec) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"stop_eps": 0.03}, {"dt_hold": 10.0}, {"stop_eps": 0.03, "dt_hold": 10.0}, {"stop_eps": 0.04, "dt_hold": 10.0}],
)
def test_ring_dop853_warns_on_non_default_early_stop(kwargs: dict[str, float]) -> None:
    ring = _ring()
    theta0 = np.zeros(16)
    baseline = ring.integrate(theta0=theta0, t_max=1.0, method="dop853")
    with pytest.warns(UserWarning, match="rk4-only"):
        traj = ring.integrate(theta0=theta0, t_max=1.0, method="dop853", **kwargs)
    assert traj.stopped_early is False
    assert traj.t[-1] == pytest.approx(1.0)
    np.testing.assert_array_equal(traj.theta_final, baseline.theta_final)


def test_ring_integrate_signature_defaults_are_numeric_and_unchanged() -> None:
    params = inspect.signature(NonlocalRingSubstrate.integrate).parameters
    assert params["stop_eps"].default == 0.04
    assert params["dt_hold"].default == 30.0
    exported = {k: params[k].default for k in ("stop_eps", "dt_hold")}
    assert json.loads(json.dumps(exported)) == {"stop_eps": 0.04, "dt_hold": 30.0}
