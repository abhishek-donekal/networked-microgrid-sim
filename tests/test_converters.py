"""Checks on the DC/DC converter control loops. Run:  .venv\\Scripts\\python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mgsim import build_system, default_params  # noqa: E402
from mgsim.converters import CP_MAX, LAMBDA_OPT, RHO_AIR  # noqa: E402

DT = 2e-4


def quiet_params():
    """Defaults with steady wind, so results are deterministic and settle."""
    p = default_params()
    p["MG1"]["Wind"]["turbulence"] = 0.0
    return p


def settled(p=None, t=1.0, record_every=5):
    sim = build_system(p or quiet_params(), dt=DT, record_every=record_every)
    sim.initialize(3.0)
    return sim, sim.run(t)


def window(res, key, t0):
    return res[key][res.t >= t0]


# ---- every converter ------------------------------------------------------
def test_duty_cycle_follows_boost_law():
    sim, _ = settled()
    for d in sim.dev.values():
        if hasattr(d, "bridge"):
            ideal = 1.0 - d.v_in() / sim.v(d.node)
            assert d.bridge.d == pytest.approx(ideal, abs=0.01), d.name


def test_inner_current_loops_track_reference():
    sim, _ = settled()
    for d in sim.dev.values():
        if hasattr(d, "bridge"):
            b = d.bridge
            ref = min(max(d.i_ref, b.i_min), b.i_max)
            assert abs(b.i - ref) < 0.01 * b.i_max, d.name


# ---- solar ----------------------------------------------------------------
@pytest.mark.parametrize("method", ["po", "inc"])
def test_mppt_tracks_maximum_power(method):
    p = quiet_params()
    p["MG1"]["SolarPV"]["mppt"] = method
    sim, res = settled(p, t=1.0)
    pv = window(res, "p.MG1.SolarPV", 0.5).mean()
    avail = res.at("avail.MG1.SolarPV", 0.9)
    assert pv > 0.985 * avail          # converter conduction loss is ~0.5 %
    if method == "po":                 # perturb & observe keeps perturbing around the MPP
        assert window(res, "vin.MG1.SolarPV", 0.5).std() > 0.2


def test_mppt_follows_irradiance_drop():
    p = quiet_params()
    p["MG1"]["SolarPV"]["irradiance"] = [(0, 1000.0), (0.5, 500.0)]
    sim, res = settled(p, t=3.0)
    avail = res.at("avail.MG1.SolarPV", 2.9)
    assert avail == pytest.approx(15e3, rel=0.05)
    assert window(res, "p.MG1.SolarPV", 2.5).mean() > 0.985 * avail


def test_pv_curtails_on_bus_overvoltage():
    sim, _ = settled()
    pv = sim.dev["MG1.SolarPV"]
    pv.curtail = 0.5                   # EMS asks for half power
    res = sim.run(3.0)
    assert window(res, "p.MG1.SolarPV", 2.5).mean() == pytest.approx(0.5 * pv.avail, rel=0.05)
    assert pv.v_pv > pv.array.mpp()[0]          # operating right of the MPP


# ---- battery --------------------------------------------------------------
def test_battery_holds_bus_on_droop_line():
    p = quiet_params()
    p["voltage_restoration"] = False          # primary droop only
    sim = build_system(p, dt=DT)
    sim.initialize(3.0)
    sim.at(0.1, lambda s: s.breaker("feeder_MG3", False))      # MG3 alone
    sim.run(4.0)
    b = sim.dev["MG3.Battery"]
    assert sim.v("MG3") == pytest.approx(750.0 - b.r_droop * b.i, abs=0.5)
    assert b.p > 0 and b.soc < 0.6


# ---- fuel cell ------------------------------------------------------------
def test_fuel_cell_current_is_slew_limited():
    sim = build_system(quiet_params(), dt=DT, record_every=50)
    sim.initialize(3.0)
    sim.at(0.1, lambda s: s.breaker("feeder_MG3", False))
    res = sim.run(3.0)
    fc = sim.dev["MG3.FuelCell"]
    i = res["iL.MG3.FuelCell"]
    rate = np.diff(i) / np.diff(res.t)
    assert rate.max() <= 1.1 * fc.ramp
    assert fc.h2_kg > 0


# ---- wind -----------------------------------------------------------------
def test_wind_mppt_holds_optimal_tip_speed_ratio():
    p = quiet_params()
    p["MG1"]["Wind"]["wind_speed"] = 9.0
    sim, _ = settled(p, t=6.0)
    w = sim.dev["MG1.Wind"]
    assert w.w * w.radius / w.vw == pytest.approx(LAMBDA_OPT, rel=0.02)
    p_ideal = 0.5 * RHO_AIR * w.area * CP_MAX * 9.0 ** 3
    assert w.p == pytest.approx(p_ideal, rel=0.03)
    assert w.beta == 0.0


def test_wind_pitch_limits_power_above_rated():
    p = quiet_params()
    p["MG1"]["Wind"]["wind_speed"] = 15.0
    sim, _ = settled(p, t=8.0)
    w = sim.dev["MG1.Wind"]
    assert 0.9 * w.p_rated < w.p <= 1.02 * w.p_rated
    assert w.beta > 1.0
    assert w.w == pytest.approx(w.w_rated, rel=0.05)


# ---- EV -------------------------------------------------------------------
def test_ev_charges_constant_current_then_constant_voltage():
    sim, _ = settled()
    ev = sim.dev["MG1.EV"]
    assert -ev.bridge.i == pytest.approx(ev.i_cc, rel=0.01)       # CC phase

    p = quiet_params()
    p["MG1"]["EV"].update(soc=0.97, soc_max=1.0)
    sim, _ = settled(p, t=2.0)
    ev = sim.dev["MG1.EV"]
    assert ev.v_in() == pytest.approx(ev.v_cv, abs=0.5)            # CV phase
    assert -ev.bridge.i < 0.8 * ev.i_cc                           # current tapering


# ---- consistency with the ideal models ------------------------------------
def test_detailed_matches_ideal_in_steady_state():
    out = {}
    for mode in ("ideal", "detailed"):
        p = quiet_params()
        p["MG1"]["Wind"]["wind_speed"] = 12.0          # both models give rated 15 kW
        p["converter_models"] = mode
        sim, _ = settled(p, t=1.0)
        out[mode] = sim
    for node in ("MG1", "MG2", "MG3"):
        assert out["detailed"].v(node) == pytest.approx(out["ideal"].v(node), abs=1.5)
    for name in ("MG2.Battery", "MG3.Battery"):
        assert out["detailed"].dev[name].p == pytest.approx(out["ideal"].dev[name].p, abs=1.5e3)


def test_turbulent_wind_is_reproducible():
    a = build_system(default_params(), dt=1e-3).dev["MG1.Wind"].wind
    b = build_system(default_params(), dt=1e-3).dev["MG1.Wind"].wind
    ts = np.linspace(0, 20, 50)
    assert [a(t) for t in ts] == [b(t) for t in ts]
    assert np.std([a(t) for t in ts]) > 0.3
