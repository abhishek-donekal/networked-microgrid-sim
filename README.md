# mgsim: hybrid AC/DC networked microgrid simulator

Python time-domain simulator of a three-microgrid hybrid AC/DC system
(two interlinking converters, batteries, supercapacitor, fuel cells, EVs,
solar and wind), for control and energy-management experiments.

**Live demo:** <https://abhishek-donekal.github.io/networked-microgrid-sim/> —
the same Python model running in your browser via Pyodide: trip breakers and
move load/renewable sliders while it runs in real time.
There is also a [recorded baseline scenario](https://abhishek-donekal.github.io/networked-microgrid-sim/playback.html)
and the [system architecture](https://abhishek-donekal.github.io/networked-microgrid-sim/architecture.svg).

## Run

From this folder (Windows):

    .venv\Scripts\python examples\run_baseline.py     # writes results\baseline.csv and .png
    .venv\Scripts\python -m pytest -q                 # sanity tests

To recreate the environment: `python -m venv .venv` then
`.venv\Scripts\python -m pip install numpy matplotlib pytest`.

## Layout

| File | Contents |
|---|---|
| `mgsim/system.py` | The architecture and every parameter (`DEFAULTS`). Start here. |
| `mgsim/devices.py` | Battery, SuperCap, FuelCell, EV, Renewable (PV / wind), Load |
| `mgsim/ac.py` | Grid, AC buses, AC loads, interlinking converters (IBR 01 / 02) |
| `mgsim/control.py` | Supervisory controllers (secondary voltage restoration) |
| `mgsim/core.py` | DC network solver, simulator loop, results, plotting |
| `examples/run_baseline.py` | Example scenario to copy for new experiments |

## Converter control (mgsim/converters.py)

Each DC source sits behind an averaged half-bridge DC/DC converter. An
inner PI loop regulates the inductor current by setting the duty cycle
(bandwidth 100-250 Hz). What sets that current reference is specific to each
source:

| Source | Outer control | Source model |
|---|---|---|
| Solar PV | MPPT (perturb & observe or incremental conductance, 50 Hz, 2 V steps) -> PV-voltage PI; power-limiting mode for curtailment or bus over-voltage | Datasheet I-V curve vs irradiance and temperature, input capacitor |
| Battery | V-I droop -> DC-bus voltage PI, with power and SOC limits | OCV(SOC) curve, R0 + R1‖C1, coulomb counting |
| Supercapacitor | High-pass-filtered droop + slow charge restoration | Capacitor bank + ESR |
| Fuel cell | Slow droop -> stack-current slew limit (fuel and air delivery) | Polarisation curve, Faraday H2 use |
| Wind | Optimal-torque MPPT below rated; torque cap + pitch PI above rated | Cp(λ, β) aerodynamics, rotor inertia, PMSG + rectifier |
| EV | CC-CV charging, or V2G droop | Same battery model as above |

Switching ripple is not modelled (the duty cycle is continuous). Variability
is: `cloud_variability` on the PV and `turbulence` on the wind (on by
default) are reproducible coloured noise. To use the old first-order
sources, set `p["converter_models"] = "ideal"`.

Extra recorded signals: `d.<dev>` duty cycle, `iL.<dev>` inductor current,
`vin.<dev>` source-side voltage, `vref.<pv>` MPPT reference, `irr.<pv>`
irradiance, `wind.<wt>`, `rpm.<wt>`, `pitch.<wt>`.

## Voltage band, ratings and currents

- Ratings: DC buses 750 V, AC buses 480 V line-to-line at 60 Hz. Both are
  held within ±5 % (`p["v_band"] = 0.05`). DC band: 712.5-787.5 V.
- Secondary control (`p["voltage_restoration"] = True`, the default) pulls
  each microgrid bus back to 750 V after droop. It has anti-windup: it stops
  integrating once every source in that microgrid is at its limit.
- Secondary frequency control (`p["frequency_restoration"] = True`) shifts
  the grid-forming IBRs' P-f droop lines together. After islanding or a load
  change, the island returns to 60 Hz in about 2 s, and load sharing is
  unchanged.
- DC bus signalling handles demand above supply, without any communication:
  - Between 0.97 and 0.96 pu, EVs fold their charging back to zero.
  - Between 0.96 and 0.95 pu, EVs with more than 30 % charge discharge.
  - Between 0.955 and 0.95 pu, the non-critical share of each DC load is
    shed (`p["load_flex"]`, for example 50 % of the common DC load).
- AC voltage:
  - Grid-tied, it is 480 V.
  - Islanded, the grid-forming IBRs set it, limited by their DC bus
    (0.98·Vdc/√2).
  - A dead island is at 0 V.
- `Results.band_report()` reports each bus's min and max voltage and how long
  it spent outside the band.

Recorded signals:

| Signal | Meaning | Unit |
|---|---|---|
| `i.<device>` | Current of each DC device | A |
| `i.<line>` | Current in each DC and AC feeder | A |
| `i.grid` | Grid current | A |
| `vac.<ac bus>` | AC bus voltage | V |
| `iac.<ibr>` | IBR AC-side current | A |
| `idc.<ibr>` | IBR DC-side current | A |
| `shed.<load>` | Load shed | W |

AC currents are I = P/(√3·V) at unity power factor.

## Writing an experiment

    from mgsim import build_system, default_params, kW

    p = default_params()
    p["MG3"]["load"] = [(0, 30*kW), (2, 50*kW)]        # load step at t = 2 s
    sim = build_system(p)
    sim.initialize()                                   # settle to steady state first

    sim.at(3.0, lambda s: s.breaker("grid", False))    # island at t = 3 s
    sim.every(0.1, my_ems)                             # your controller, every 100 ms

    res = sim.run(6.0)
    res["v.MG3"]; res.to_csv("out.csv")

To branch several contingencies from one settled state (ParaEMT-style snapshots):

    base = build_system(); base.initialize()
    base.save("settled.pkl")                 # lambdas aren't picklable; use
    case = base.snapshot()                   # named functions with save()
    case.at(1.0, lambda s: s.breaker("tie", False))
    res = case.run(5.0)

Breakers: `grid`, `feeder_AC1`, `feeder_AC2`, `tie`, `feeder_MG1/2/3`, any
device name (`MG1.SolarPV`), `IBR01`, `IBR02`, any load name.

A controller is a function `f(sim)`. It can read `sim.v("MG1")`,
`sim.dev["MG1.Battery"].soc` / `.p`, `sim.ac.ibr["IBR01"].p_dc`, and write
`.dv_sec`, `.p_bias`, `.mode` (EV), `.curtail` (PV / wind), and for an IBR
`.p_set` and `.gfl_mode` (`"vdc_droop"` or `"pq"`).

Recorded signals: `v.<bus>`, `i.<line>`, `p.<device>`, `soc.<storage>`,
`avail.<renewable>`, `h2_kg.<fuelcell>`, `f.<ac bus>`, `p.grid`,
`gfm.<ibr>`, `unserved.<ac load>`. Power is positive into a DC bus; IBR power
is positive AC to DC; `p.grid` is positive when importing.

## What the model is, and is not

- Averaged models: each converter is a controlled current source with a
  first-order response. No switching, harmonics or inner-loop detail.
- DC side: bus capacitances and R-L lines solved by the trapezoidal-rule
  companion-model (nodal) method, the standard EMT formulation; set
  `p["solver"] = "euler"` for heavily damped long runs with large steps.
- AC side: active power, frequency and a bus voltage magnitude. The voltage
  is set by the grid or by the grid-forming IBRs' DC-bus limit. There is no
  reactive power, line impedance or synchronisation transient. Reconnection to the
  grid is instantaneous.
- Grid-forming IBRs sharing an island split load by their droop gains
  instantly; only the frequency is filtered.
- Each AC feeder and each converter is one breaker (the drawing shows two in
  series).
- All ratings, impedances and control gains in `DEFAULTS` are placeholders.
