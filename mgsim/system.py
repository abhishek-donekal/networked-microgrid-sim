"""The hybrid AC/DC networked microgrid from microgrid-architecture.jpg.

    Grid --[grid]-- MAIN ----[feeder_AC1]---- AC1 --IBR01-- DC1 --[feeder_MG1]-- MG1
                     |                                       |
                     |                                     [tie]
                     |                                       |
                     +-------[feeder_AC2]---- AC2 --IBR02-- DCC --[feeder_MG2]-- MG2
                                                             +----[feeder_MG3]-- MG3

Names in [brackets] are breakers: sim.breaker("tie", False) opens the tie-line.

ALL NUMBERS IN `DEFAULTS` ARE PLACEHOLDERS, not values from the lab testbed.
Replace them with the real ratings before drawing conclusions.
"""
from __future__ import annotations

import copy

from .ac import ACLoad, ACSide, IBR
from .control import attach_voltage_restoration
from .converters import (BatteryConverter, Cloudy, EVCharger, FuelCellConverter,
                         PVAvail, PVBoost, SuperCapConverter, Turbulent, WindAvail,
                         WindConverter)
from .core import DCNetwork, Simulator, as_profile
from .devices import EV, Battery, FuelCell, Load, Renewable, SuperCap

kW = 1e3
kWh = 1e3

DEFAULTS = {
    "v_dc": 750.0,            # V, nominal DC bus voltage
    "v_ac": 480.0,            # V, nominal AC bus voltage (line-to-line RMS)
    "f": 60.0,                # Hz
    "v_band": 0.05,           # allowed DC voltage band, +-5 % (712.5 - 787.5 V)
    "voltage_restoration": True,   # secondary control returns MG buses to 750 V
    "frequency_restoration": True, # secondary control returns an island to 60 Hz
    # Non-critical fraction of each DC load, shed smoothly between 0.955 and
    # 0.95 pu so the bus stays inside its band when demand exceeds supply.
    "load_flex": {"DCLoad.common": 0.5, "MG1.Load": 0.25, "MG2.Load": 0.25,
                  "MG3.Load": 0.25},
    "bus_C": 10e-3,           # F, lumped capacitance of each DC bus
    "solver": "trapezoidal",  # "trapezoidal" (EMT-style) or "euler" (long runs)
    "converter_models": "detailed",   # "detailed": each source behind a DC/DC converter
                                      # with its control loops (mgsim/converters.py);
                                      # "ideal": first-order sources (mgsim/devices.py)
    "lines": {                # R in ohm, L in henry (cable inductance)
        "feeder_MG1": {"R": 0.02, "L": 60e-6},
        "feeder_MG2": {"R": 0.02, "L": 60e-6},
        "feeder_MG3": {"R": 0.03, "L": 90e-6},
        "tie":        {"R": 0.05, "L": 150e-6},
    },
    "ibr": {
        "IBR01": {"s_rated": 100 * kW},
        "IBR02": {"s_rated": 100 * kW},
    },
    "ac_loads": {             # W
        "ACLoad.common": 30 * kW, "ACLoad.1": 20 * kW, "ACLoad.2": 20 * kW,
    },
    "dc_common_load": 20 * kW,
    "MG1": {
        "load": 40 * kW,
        "Battery": {"p_max": 50 * kW, "energy_wh": 100 * kWh, "soc": 0.6},
        "FuelCell": {"p_max": 30 * kW},
        "EV": {"p_max": 11 * kW, "energy_wh": 60 * kWh, "soc": 0.4},
        "SolarPV": {"p_stc": 30 * kW, "irradiance": 1000.0},           # W/m^2
        "Wind": {"p_rated": 15 * kW, "wind_speed": 11.0, "turbulence": 0.10},  # m/s
    },
    "MG2": {
        "load": 35 * kW,
        "SuperCap": {"p_max": 50 * kW, "energy_wh": 0.2 * kWh},
        "Battery": {"p_max": 40 * kW, "energy_wh": 80 * kWh, "soc": 0.6},
        "FuelCell": {"p_max": 30 * kW},
        "EV": {"p_max": 11 * kW, "energy_wh": 60 * kWh, "soc": 0.4},
    },
    "MG3": {
        "load": 30 * kW,
        "Battery": {"p_max": 40 * kW, "energy_wh": 80 * kWh, "soc": 0.6},
        "FuelCell": {"p_max": 30 * kW},
        "EV": {"p_max": 11 * kW, "energy_wh": 60 * kWh, "soc": 0.4},
    },
}

DETAILED = {"Battery": BatteryConverter, "FuelCell": FuelCellConverter, "EV": EVCharger,
            "SuperCap": SuperCapConverter, "SolarPV": PVBoost, "Wind": WindConverter}
IDEAL = {"Battery": Battery, "FuelCell": FuelCell, "EV": EV,
         "SuperCap": SuperCap, "SolarPV": Renewable, "Wind": Renewable}


def _ideal_kwargs(kind, cfg):
    """Translate detailed-model settings for the ideal renewable models."""
    if kind == "SolarPV" and "p_avail" not in cfg:
        G = as_profile(cfg.get("irradiance", 1000.0))
        if cfg.get("cloud_variability", 0) > 0:
            G = Cloudy(G, cfg["cloud_variability"], seed=cfg.get("seed", 1))
        return {"p_avail": PVAvail(G, cfg["p_stc"])}
    if kind == "Wind" and "p_avail" not in cfg:
        w = as_profile(cfg.get("wind_speed", 12.0))
        if cfg.get("turbulence", 0) > 0:
            w = Turbulent(w, cfg["turbulence"], seed=cfg.get("seed", 2))
        return {"p_avail": WindAvail(w, cfg["p_rated"], cfg.get("v_rated", 12.0))}
    return cfg


def default_params():
    """A deep copy of DEFAULTS that is safe to edit."""
    return copy.deepcopy(DEFAULTS)


def build_system(params=None, dt=1e-4, record_every=10):
    """Build the full system and return a ready-to-run Simulator."""
    p = params or default_params()
    v = p["v_dc"]

    dc = DCNetwork(method=p.get("solver", "trapezoidal"))
    for node in ("DC1", "DCC", "MG1", "MG2", "MG3"):
        dc.add_node(node, p["bus_C"], v)

    def line(name, a, b):
        ln = p["lines"][name]
        if isinstance(ln, dict):
            dc.add_line(name, a, b, ln["R"], ln.get("L", 0.0))
        else:                     # plain number = resistance only
            dc.add_line(name, a, b, float(ln))

    line("feeder_MG1", "DC1", "MG1")
    line("feeder_MG2", "DCC", "MG2")
    line("feeder_MG3", "DCC", "MG3")
    line("tie", "DC1", "DCC")

    ac = ACSide(f_grid=p["f"], v_ll=p.get("v_ac", 480.0))
    for node in ("MAIN", "AC1", "AC2"):
        ac.add_node(node)
    ac.add_grid("MAIN", "grid")
    ac.add_line("feeder_AC1", "MAIN", "AC1")
    ac.add_line("feeder_AC2", "MAIN", "AC2")
    ac.add_load(ACLoad("ACLoad.common", "MAIN", p["ac_loads"]["ACLoad.common"]))
    ac.add_load(ACLoad("ACLoad.1", "AC1", p["ac_loads"]["ACLoad.1"]))
    ac.add_load(ACLoad("ACLoad.2", "AC2", p["ac_loads"]["ACLoad.2"]))
    ac.add_ibr(IBR("IBR01", "AC1", "DC1", v_nom=v, f0=p["f"], **p["ibr"]["IBR01"]))
    ac.add_ibr(IBR("IBR02", "AC2", "DCC", v_nom=v, f0=p["f"], **p["ibr"]["IBR02"]))

    sim = Simulator(dc, ac, dt=dt, record_every=record_every)
    flex = p.get("load_flex", {})
    sim.add(Load("DCLoad.common", "DCC", p["dc_common_load"], v_nom=v,
                 flex=flex.get("DCLoad.common", 0.0)))
    ideal = p.get("converter_models", "detailed") == "ideal"
    kinds = IDEAL if ideal else DETAILED
    for mg in ("MG1", "MG2", "MG3"):
        cfg = p[mg]
        sim.add(Load(f"{mg}.Load", mg, cfg["load"], v_nom=v,
                     flex=flex.get(f"{mg}.Load", 0.0)))
        for kind, cls in kinds.items():
            if kind in cfg:
                kw = _ideal_kwargs(kind, cfg[kind]) if ideal else cfg[kind]
                sim.add(cls(f"{mg}.{kind}", mg, v_nom=v, **kw))
    if not p.get("frequency_restoration", True):
        for c in ac.ibr.values():
            c.ki_f = 0.0
    if p.get("voltage_restoration", True):
        attach_voltage_restoration(sim, nodes=("MG1", "MG2", "MG3"), v_nom=v)
    return sim
