"""Physical sanity checks. Run:  .venv\\Scripts\\python -m pytest -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mgsim import attach_voltage_restoration, build_system, default_params  # noqa: E402

DT = 2e-4


def dc_power_sum(sim):
    """Net power into the DC network minus line losses (W). ~0 in steady state."""
    total = sum(d.p for d in sim.dev.values())
    total += sum(c.p_dc for c in sim.ac.ibr.values())
    total -= sum(sim.dc.line_loss(n) for n in sim.dc.lines)
    return total


def test_dc_power_balance_grid_tied():
    sim = build_system(dt=DT)
    sim.run(4.0)
    throughput = sum(abs(d.p) for d in sim.dev.values())
    assert abs(dc_power_sum(sim)) < 0.005 * throughput


def test_ac_power_balance_grid_tied():
    sim = build_system(dt=DT)
    sim.run(1.0)
    ac = sim.ac
    expected = sum(l.p for l in ac.loads.values()) + sum(c.p_ac for c in ac.ibr.values())
    assert ac.p_grid == pytest.approx(expected, rel=1e-9)
    assert all(c.mode == "GFL" for c in ac.ibr.values())


def test_islanding_switches_to_grid_forming():
    sim = build_system(dt=DT)
    sim.at(1.0, lambda s: s.breaker("grid", False))
    res = sim.run(2.0)
    ac = sim.ac
    assert all(c.mode == "GFM" for c in ac.ibr.values())
    assert ac.p_grid == 0.0
    assert res.at("f.MAIN", 0.9) == pytest.approx(60.0)
    f = res["f.MAIN"][res.t > 1.0]
    assert 59.0 < f.min() < 59.95                 # primary droop dip
    assert res.at("f.MAIN", 1.95) == pytest.approx(60.0, abs=0.05)   # restored
    # 70 kW of AC load, fully served, split equally between two equal IBRs
    assert sum(l.unserved for l in ac.loads.values()) == 0.0
    out = [-c.p_ac for c in ac.ibr.values()]
    assert sum(out) == pytest.approx(70e3, rel=1e-3)
    assert out[0] == pytest.approx(out[1], rel=1e-3)


def test_ac_bus_without_any_source_is_dead():
    sim = build_system(dt=DT)
    sim.at(0.5, lambda s: (s.breaker("grid", False), s.breaker("IBR01", False),
                           s.breaker("IBR02", False)))
    sim.run(1.0)
    assert sim.ac.state["MAIN"] == "dead"
    assert sim.ac.loads["ACLoad.common"].unserved == pytest.approx(30e3)


def test_isolated_microgrid_holds_voltage_and_restores():
    p = default_params()
    p["voltage_restoration"] = False
    sim = build_system(p, dt=DT)
    sim.at(0.5, lambda s: s.breaker("feeder_MG3", False))
    sim.run(3.0)
    v_droop = sim.v("MG3")
    assert 0.90 * 750 < v_droop < 750          # droop alone: sags but holds

    p2 = default_params()
    p2["voltage_restoration"] = False
    sim2 = build_system(p2, dt=DT)
    attach_voltage_restoration(sim2, nodes=("MG3",))
    sim2.at(0.5, lambda s: s.breaker("feeder_MG3", False))
    sim2.run(6.0)
    assert abs(sim2.v("MG3") - 750) < abs(v_droop - 750) / 4


def test_open_tie_line_carries_no_current():
    sim = build_system(dt=DT)
    sim.at(0.5, lambda s: s.breaker("tie", False))
    res = sim.run(1.0)
    assert abs(res.at("i.tie", 0.4)) > 1.0
    assert res.at("i.tie", 0.9) == 0.0


def test_battery_soc_follows_power():
    p = default_params()
    sim = build_system(p, dt=DT)
    sim.at(0.2, lambda s: s.breaker("feeder_MG3", False))   # MG3 battery must discharge
    soc0 = sim.dev["MG3.Battery"].soc
    sim.run(2.0)
    assert sim.dev["MG3.Battery"].p > 0
    assert sim.dev["MG3.Battery"].soc < soc0
    assert sim.dev["MG3.FuelCell"].h2_kg > 0


def test_initialize_removes_startup_transient():
    sim = build_system(dt=DT)
    sim.initialize()
    res = sim.run(0.5)
    v = res["v.MG2"]
    assert abs(v.max() - v.min()) < 2.0          # no start-up swing after settling


def test_snapshot_branches_are_independent():
    base = build_system(dt=DT)
    base.initialize()
    case_a = base.snapshot()
    case_b = base.snapshot()
    case_a.at(0.1, lambda s: s.breaker("grid", False))
    case_a.run(1.0)
    case_b.run(1.0)
    assert case_a.ac.p_grid == 0.0
    assert case_b.ac.p_grid > 1e3                # untouched branch stays grid-tied
    assert base.t == 0.0


def test_trapezoidal_line_current_matches_ohms_law():
    sim = build_system(dt=DT)
    sim.initialize()
    dc = sim.dc
    for name, ln in dc.lines.items():
        dv = dc.v[ln["a"]] - dc.v[ln["b"]]
        assert dc.line_current(name) == pytest.approx(dv / ln["R"], abs=0.5)


# ---- voltage band, AC voltage and currents ---------------------------------
@pytest.mark.parametrize("islanded", [False, True])
def test_common_dc_load_step_stays_in_band(islanded):
    """A large step on the common DC load keeps every DC bus within +-5 %."""
    p = default_params()
    p["dc_common_load"] = [(0, 20e3), (0.5, 90e3)]
    sim = build_system(p, dt=DT)
    if islanded:
        sim.breaker("grid", False)
    sim.initialize()
    res = sim.run(3.0)
    for bus, r in res.band_report(band=0.05).items():
        assert r["out_s"] == 0.0, (bus, r)
    if islanded:   # demand exceeds supply: EVs stop charging, non-critical load is shed
        assert sum(res[k][-1] for k in res.keys("shed.")) > 0
        ev_charging = sum(min(sim.dev[n].p, 0.0) for n in sim.dev if n.endswith(".EV"))
        assert ev_charging > -2e3                 # ~33 kW of EV charging folded back to a trickle


def test_ac_voltage_and_currents():
    sim = build_system(dt=DT)
    sim.initialize()
    res = sim.run(0.2)
    for n in ("MAIN", "AC1", "AC2"):
        assert res.at("vac." + n, 0.1) == pytest.approx(480.0)
    # I = P / (sqrt(3) V) for the three-phase AC load at unity power factor
    assert res.at("i.ACLoad.common", 0.1) == pytest.approx(30e3 / (3 ** 0.5 * 480), rel=1e-3)
    # DC device and line currents are recorded and match P = V I
    assert res.at("i.MG1.Load", 0.1) * res.at("v.MG1", 0.1) == pytest.approx(
        res.at("p.MG1.Load", 0.1), rel=1e-3)
    assert "i.feeder_AC1" in res.signals and "idc.IBR01" in res.signals


def test_islanded_ac_voltage_limited_by_dc_bus():
    """A grid-forming IBR cannot form more AC voltage than its DC bus allows."""
    sim = build_system(dt=DT)
    sim.at(0.2, lambda s: s.breaker("grid", False))
    sim.run(1.0)
    assert sim.ac.v_node["MAIN"] == pytest.approx(480.0, rel=1e-3)
    ibr = sim.ac.ibr["IBR01"]
    assert ibr.v_ac_max(600.0) < 480.0 < ibr.v_ac_max(750.0)
