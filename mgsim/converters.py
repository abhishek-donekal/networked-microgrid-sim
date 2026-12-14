"""Detailed DC-side sources, each behind a DC/DC converter with its own control loops.

Every source connects to its DC bus through an averaged half-bridge
(bidirectional boost) converter. Its inductor current is regulated by a PI
loop that sets the duty cycle. What sets the current reference depends on
the source:

  Solar PV   MPPT (perturb & observe, or incremental conductance)
             -> PV-voltage PI -> inductor-current PI -> duty cycle
  Battery    V-I droop -> DC-bus voltage PI -> inductor-current PI
  SuperCap   high-pass droop + charge restoration -> inductor-current PI
  Fuel cell  slow droop with a stack-current slew limit -> inductor-current PI
  Wind       optimal-torque MPPT + pitch control -> inductor-current PI
  EV charger CC-CV charging, or V2G droop -> inductor-current PI

The physics behind each converter is modelled too: the PV array's I-V
curve and input capacitor, the battery's open-circuit voltage curve and
polarisation, the fuel-cell polarisation curve and hydrogen use, the
supercapacitor's voltage, and the wind rotor's aerodynamics and inertia.

"Averaged" means switching ripple is not modelled: the duty cycle is a
continuous variable, saturated to [0, 1].
"""
from __future__ import annotations

import math

import numpy as np

from .core import as_profile, lag
from .devices import Device

H_MAX = 5e-4               # largest internal integration step for converter dynamics (s)
F_FARADAY = 96485.0        # C/mol
M_H2 = 2.016e-3            # kg/mol
H2_LHV_WH_PER_KG = 33_330.0
RHO_AIR = 1.225            # kg/m^3


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# --------------------------------------------------------------------------
# Controller and profile building blocks
# --------------------------------------------------------------------------
class PI:
    """PI controller with output limits and anti-windup.

    The integrator stops integrating when the output is saturated in the
    direction of the error, and is itself kept inside the output range.
    Limits can be passed per call, for loops whose limits move.
    """

    def __init__(self, kp, ki, lo=-math.inf, hi=math.inf):
        self.kp, self.ki = kp, ki
        self.lo, self.hi = lo, hi
        self.integ = 0.0

    def step(self, e, h, lo=None, hi=None):
        lo = self.lo if lo is None else lo
        hi = self.hi if hi is None else hi
        if hi < lo:
            hi = lo
        u = self.kp * e + self.integ
        if not ((u >= hi and e > 0) or (u <= lo and e < 0)):
            self.integ += self.ki * e * h
        self.integ = clamp(self.integ, lo, hi)
        return clamp(self.kp * e + self.integ, lo, hi)

    def reset(self, value=0.0):
        self.integ = value


class OUNoise:
    """Reproducible coloured noise: zero mean, unit variance, correlation time tau.

    Sampled on a fixed time grid and interpolated, so the value at a given
    time does not depend on the simulator's step size.
    """

    def __init__(self, tau=5.0, seed=0, grid=0.05, t0=-60.0):
        self.tau, self.grid, self.t0 = tau, grid, t0
        self.rng = np.random.default_rng(seed)
        self.v = np.array([self.rng.standard_normal()])

    def _extend(self, n):
        a = math.exp(-self.grid / self.tau)
        s = math.sqrt(1.0 - a * a)
        z = self.rng.standard_normal(n)
        new = np.empty(n)
        x = self.v[-1]
        for k in range(n):
            x = a * x + s * z[k]
            new[k] = x
        self.v = np.concatenate([self.v, new])

    def __call__(self, t):
        x = max((t - self.t0) / self.grid, 0.0)
        i = int(x)
        if i + 1 >= len(self.v):
            self._extend(max(i + 2 - len(self.v), 2000))
        f = x - i
        return self.v[i] * (1.0 - f) + self.v[i + 1] * f


class Cloudy:
    """Irradiance with passing-cloud variability: base(t) * (1 + variability * noise)."""

    def __init__(self, base, variability=0.15, tau=8.0, seed=1):
        self.base = as_profile(base)
        self.variability = variability
        self.noise = OUNoise(tau, seed)

    def __call__(self, t):
        return max(0.0, self.base(t) * clamp(1.0 + self.variability * self.noise(t), 0.1, 1.15))


class Turbulent:
    """Wind speed with turbulence: mean(t) * (1 + intensity * noise)."""

    def __init__(self, mean, intensity=0.1, tau=4.0, seed=2):
        self.mean = as_profile(mean)
        self.intensity = intensity
        self.noise = OUNoise(tau, seed)

    def __call__(self, t):
        return max(0.0, self.mean(t) * (1.0 + self.intensity * self.noise(t)))


# --------------------------------------------------------------------------
# The converter
# --------------------------------------------------------------------------
class HalfBridge:
    """Averaged half-bridge (bidirectional boost) between a source and the bus.

        L di/dt = v_in - R i - (1 - d) v_bus        bus current = (1 - d) i

    The inductor current i (positive = from the source to the bus) follows
    i_ref through a PI loop of bandwidth f_bw that sets the duty cycle d,
    with v_in and R*i fed forward. When d saturates the loop loses control,
    as in the real converter. If i_min >= 0 the converter is unidirectional
    (a diode blocks reverse current). Current beyond 1.5x the rating is
    clamped, standing in for the hardware over-current limit.
    """

    def __init__(self, L, R, f_bw, i_max, i_min):
        wc = 2.0 * math.pi * f_bw
        self.L, self.R = L, R
        self.i_max, self.i_min = i_max, i_min
        self.pi = PI(L * wc, L * wc * wc / 20.0)
        self.i = 0.0
        self.d = 0.0

    def step(self, i_ref, v_in, v_bus, h):
        i_ref = clamp(i_ref, self.i_min, self.i_max)
        base = v_in - self.R * self.i
        # duty cycle d in [0, 1]  <=>  inductor voltage u in [base - v_bus, base]
        u = self.pi.step(i_ref - self.i, h, base - v_bus, base)
        v_sw = base - u
        self.d = 1.0 - v_sw / v_bus
        self.i += h / self.L * u
        lo = 0.0 if self.i_min >= 0 else 1.5 * self.i_min
        self.i = clamp(self.i, lo, 1.5 * self.i_max)
        return v_sw * self.i / v_bus

    def reset(self):
        self.i = self.d = 0.0
        self.pi.reset()


class ConverterDevice(Device):
    """A source behind a HalfBridge. Subclasses provide:

    outer(t, v, dt) : the source's control loops; sets self.i_ref
    v_in()          : source-side voltage
    integrate(h)    : advance the source's own states with current bridge.i
    """

    restore_voltage = False     # included in secondary voltage restoration?

    def __init__(self, name, node, v_nom, bridge):
        super().__init__(name, node)
        self.v_nom = v_nom
        self.bridge = bridge
        self.i_ref = 0.0
        self.dv_sec = 0.0       # secondary-control voltage shift (V)
        self.p_bias = 0.0       # EMS power offset (W)

    def step(self, t, v, dt):
        n = 1 if dt <= H_MAX else math.ceil(dt / H_MAX - 1e-9)
        h = dt / n
        if not self.connected or v < 1.0:
            self.i = self.p = 0.0
            self.bridge.reset()
            self.idle(t, dt, n, h)
            return 0.0
        self.outer(t, v, dt)
        acc = 0.0
        for _ in range(n):
            acc += self.bridge.step(self.i_ref, self.v_in(), v, h)
            self.integrate(h)
        self.i = acc / n
        self.p = self.i * v
        return self.i

    def idle(self, t, dt, n, h):
        for _ in range(n):
            self.integrate(h)

    def signals(self, row):
        row[f"p.{self.name}"] = self.p
        row[f"d.{self.name}"] = self.bridge.d
        row[f"iL.{self.name}"] = self.bridge.i
        row[f"vin.{self.name}"] = self.v_in()


# --------------------------------------------------------------------------
# Solar PV
# --------------------------------------------------------------------------
class PVArray:
    """PV array I-V curve from datasheet values (explicit single-exponential model).

        I(V) = Isc * (1 - C1 * (exp(V / (C2 * Voc)) - 1))

    Isc scales with irradiance and temperature; Voc shifts with temperature
    and logarithmically with irradiance.
    """

    def __init__(self, p_stc, v_mp=400.0, v_oc=480.0, isc_ratio=1.07,
                 alpha=0.0005, beta=-0.0029):
        self.vmp, self.voc0 = v_mp, v_oc
        self.imp = p_stc / v_mp
        self.isc0 = isc_ratio * self.imp
        self.c2 = (v_mp / v_oc - 1.0) / math.log(1.0 - self.imp / self.isc0)
        self.c1 = (1.0 - self.imp / self.isc0) * math.exp(-v_mp / (self.c2 * v_oc))
        self.alpha, self.beta = alpha, beta
        self.vt = 0.05 * v_oc
        self.G = self.T = None
        self.set_conditions(1000.0, 25.0)

    def set_conditions(self, G, T):
        self.G, self.T = G, T
        g = max(G, 1.0)
        self.isc = self.isc0 * g / 1000.0 * (1.0 + self.alpha * (T - 25.0))
        self.voc = max(1.0, self.voc0 * (1.0 + self.beta * (T - 25.0)) + self.vt * math.log(g / 1000.0))
        self._k = 1.0 / (self.c2 * self.voc)

    def current(self, v):
        return max(0.0, self.isc * (1.0 - self.c1 * (math.exp(min(v * self._k, 60.0)) - 1.0)))

    def conductance(self, v):
        """dI/dV (negative) at voltage v."""
        if self.current(v) <= 0.0:
            return 0.0
        return -self.isc * self.c1 * math.exp(min(v * self._k, 60.0)) * self._k

    def mpp(self):
        """(V, P) at the maximum power point under the present conditions."""
        v = np.linspace(0.4 * self.voc, self.voc, 400)
        p = v * np.maximum(0.0, self.isc * (1.0 - self.c1 * (np.exp(v * self._k) - 1.0)))
        k = int(np.argmax(p))
        return float(v[k]), float(p[k])


class PVBoost(ConverterDevice):
    """PV array -> boost converter with MPPT.

    Control chain: MPPT (every mppt_period) sets the PV-voltage reference ->
    PV-voltage PI sets the inductor-current reference (with the PV current
    fed forward) -> inductor-current PI sets the duty cycle.

    mppt        : "po" (perturb & observe) or "inc" (incremental conductance)
    irradiance  : W/m^2, a number, (t, value) points, or a callable
    cloud_variability : 0 for a clear sky; ~0.1-0.3 adds passing clouds
    curtail     : EMS setpoint in [0, 1], a fraction of the MPP power
    Above v_curt[0] pu bus voltage the MPPT moves off the maximum power
    point toward open circuit to limit power (zero output at v_curt[1]).
    """

    def __init__(self, name, node, p_stc, irradiance=1000.0, temperature=25.0,
                 cloud_variability=0.0, seed=1, v_nom=750.0, mppt="po",
                 mppt_period=0.02, mppt_step=2.0, c_in=3e-3, L=3e-3, R_L=0.03,
                 f_bw=150.0, kp_v=1.0, ki_v=15.0, v_curt=(1.05, 1.10)):
        array = PVArray(p_stc)
        bridge = HalfBridge(L, R_L, f_bw, i_max=1.2 * array.isc0, i_min=0.0)
        super().__init__(name, node, v_nom, bridge)
        self.array = array
        G = as_profile(irradiance)
        self.irradiance = Cloudy(G, cloud_variability, seed=seed) if cloud_variability > 0 else G
        self.temperature = as_profile(temperature)
        self.mppt = mppt
        self.mppt_period, self.mppt_step = mppt_period, mppt_step
        self.c_in = c_in
        self.pi_v = PI(kp_v, ki_v)
        self.v_curt = v_curt
        self.curtail = 1.0
        self.v_pv = self.v_ref = array.vmp
        self.i_pv = array.current(self.v_pv)
        self.avail = 0.0
        self._next = None
        self._prev = (self.v_pv, self.v_pv * self.i_pv, self.i_pv)

    def outer(self, t, v, dt):
        a = self.array
        G, T = self.irradiance(t), self.temperature(t)
        if G != a.G or T != a.T:
            a.set_conditions(G, T)
            self.i_pv = a.current(self.v_pv)
        if self._next is None or t >= self._next - 1e-12:
            self._next = t + self.mppt_period
            self._track(v)
        im = self.bridge.i_max
        self.i_ref = self.i_pv + self.pi_v.step(self.v_pv - self.v_ref, dt, -im, im)

    def _track(self, v_bus):
        a = self.array
        _, p_mpp = a.mpp()
        self.avail = p_mpp
        lo, hi = self.v_curt
        k = clamp((hi - v_bus / self.v_nom) / (hi - lo), 0.0, 1.0)
        p_lim = p_mpp * k * self.curtail
        v, i = self.v_pv, self.i_pv
        p = v * i
        v0, p0, i0 = self._prev
        dv, dp, di = v - v0, p - p0, i - i0
        step = self.mppt_step
        if p_lim < 0.999 * p_mpp:                   # power limiting: work right of the MPP
            if p > p_lim:
                self.v_ref += step
            elif p < 0.97 * p_lim:
                self.v_ref -= step
        elif self.mppt == "inc":                    # incremental conductance
            if abs(dv) < 1e-9:
                if abs(di) > 1e-9:
                    self.v_ref += step if di > 0 else -step
            elif v > 0:
                g = di / dv + i / v                 # proportional to dP/dV
                if abs(g) > 0.005 * i / v:
                    self.v_ref += step if g > 0 else -step
        elif dp != 0.0:                             # perturb & observe
            self.v_ref += step if (dp > 0) == (dv > 0) else -step
        self.v_ref = clamp(self.v_ref, 0.4 * a.voc0, a.voc)
        self._prev = (v, p, i)

    def v_in(self):
        return self.v_pv

    def integrate(self, h):
        # input capacitor  C dv/dt = I_pv(v) - i_L, linearised implicit step (stable for any h)
        a = self.array
        g = a.conductance(self.v_pv)
        self.v_pv = max(0.0, self.v_pv + h * (a.current(self.v_pv) - self.bridge.i) / (self.c_in - h * g))
        self.i_pv = a.current(self.v_pv)

    def idle(self, t, dt, n, h):
        self.v_pv = self.array.voc     # open circuit
        self.i_pv = 0.0

    def signals(self, row):
        super().signals(row)
        row[f"avail.{self.name}"] = self.avail
        row[f"vref.{self.name}"] = self.v_ref
        row[f"irr.{self.name}"] = self.array.G


# --------------------------------------------------------------------------
# Battery and EV
# --------------------------------------------------------------------------
OCV_SOC = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
OCV_CELL = (3.00, 3.30, 3.45, 3.55, 3.62, 3.67, 3.72, 3.79, 3.88, 3.97, 4.07, 4.18)   # Li-ion NMC


class BatteryPack:
    """Equivalent circuit: OCV(SOC) - R0 - (R1 || C1), coulomb-counted SOC.

    Current i is positive when discharging. Losses come from R0 and R1.
    """

    def __init__(self, energy_wh, soc=0.6, n_series=110, r0=None, r1=None, tau1=30.0):
        self.n = n_series
        self.ah = energy_wh / (n_series * 3.7)
        self.r0 = r0 if r0 is not None else 0.0011 * n_series * 50.0 / self.ah
        self.r1 = r1 if r1 is not None else 0.6 * self.r0
        self.tau1 = tau1
        self.soc = soc
        self.v1 = 0.0
        self.refresh()

    def refresh(self):
        self.ocv = self.n * float(np.interp(self.soc, OCV_SOC, OCV_CELL))

    def terminal(self, i):
        return self.ocv - self.r0 * i - self.v1

    def update(self, i, h):
        self.soc = clamp(self.soc - i * h / (3600.0 * self.ah), 0.0, 1.0)
        self.v1 += (1.0 - math.exp(-h / self.tau1)) * (self.r1 * i - self.v1)


class BatteryConverter(ConverterDevice):
    """Battery -> bidirectional converter, regulating the DC bus.

    Control chain: V-I droop sets the bus-voltage reference
        v_ref = v_nom + dv_sec - r_droop * (i_out - p_bias / v_nom)
    -> bus-voltage PI sets the output-current reference (limited by power
    and state-of-charge limits) -> inductor-current PI sets the duty cycle.
    The integral action holds the bus exactly on the droop line, so
    batteries share load in proportion to their ratings.
    """

    restore_voltage = True

    def __init__(self, name, node, p_max, energy_wh, soc=0.6, p_charge_max=None,
                 soc_min=0.1, soc_max=0.95, v_nom=750.0, droop=0.05, n_series=110,
                 L=2e-3, R_L=0.02, f_bw=150.0, kp_v=1.0, ki_v=40.0, tau_meas=0.002,
                 **pack_kw):
        pack = BatteryPack(energy_wh, soc, n_series, **pack_kw)
        p_min = -(p_charge_max if p_charge_max is not None else p_max)
        v_low = n_series * 3.3
        bridge = HalfBridge(L, R_L, f_bw, i_max=1.25 * p_max / v_low, i_min=1.25 * p_min / v_low)
        super().__init__(name, node, v_nom, bridge)
        self.pack = pack
        self.p_max, self.p_min = p_max, p_min
        self.energy_wh = energy_wh
        self.soc_min, self.soc_max = soc_min, soc_max
        self.r_droop = droop * v_nom ** 2 / p_max
        self.pi_v = PI(kp_v, ki_v)
        self.tau_meas = tau_meas
        self.i_meas = 0.0

    @property
    def soc(self):
        return self.pack.soc

    @soc.setter
    def soc(self, value):
        self.pack.soc = value
        self.pack.refresh()

    def limits(self):
        lo = 0.0 if self.soc >= self.soc_max else self.p_min
        hi = 0.0 if self.soc <= self.soc_min else self.p_max
        return lo, hi

    def outer(self, t, v, dt):
        self.pack.refresh()
        self.i_meas += lag(dt, self.tau_meas) * (self.i - self.i_meas)
        v_ref = self.v_nom + self.dv_sec - self.r_droop * (self.i_meas - self.p_bias / self.v_nom)
        lo, hi = self.limits()
        i_out = self.pi_v.step(v_ref - v, dt, lo / v, hi / v)
        self.i_ref = i_out * v / max(self.v_in(), 1.0)

    def v_in(self):
        return self.pack.terminal(self.bridge.i)

    def integrate(self, h):
        self.pack.update(self.bridge.i, h)

    def signals(self, row):
        super().signals(row)
        row[f"soc.{self.name}"] = self.soc


class EVCharger(BatteryConverter):
    """EV battery behind a bidirectional DC charger.

    mode="charge" : CC-CV charging. Constant current until the pack reaches
                    its CV voltage, then a PI loop holds that voltage while
                    the current tapers. DC bus signalling: charging folds
                    back as the bus sags from 0.97 to 0.96 pu, and below
                    0.96 pu the charger discharges (up to p_max at 0.95 pu)
                    to support the bus, while the pack is above soc_support.
    mode="v2g"    : regulates the bus like a battery (droop + voltage PI).
    mode="idle"   : plugged in, no power.
    """

    restore_voltage = False

    def __init__(self, name, node, p_max, energy_wh, p_charge=None, soc=0.4,
                 mode="charge", n_series=96, cell_v_max=4.15, fold=(0.96, 0.97),
                 support=(0.95, 0.96), soc_support=0.3, **kw):
        super().__init__(name, node, p_max, energy_wh, soc=soc, n_series=n_series, **kw)
        self.p_charge = p_charge if p_charge is not None else p_max
        self.i_cc = self.p_charge / (n_series * 3.7)
        self.v_cv = n_series * cell_v_max
        self.mode = mode
        self.fold, self.support, self.soc_support = fold, support, soc_support
        self.pi_cv = PI(2.0, 20.0, 0.0, self.i_cc)
        self.pi_cv.reset(self.i_cc)

    def outer(self, t, v, dt):
        if self.mode == "v2g":
            return super().outer(t, v, dt)
        self.pack.refresh()
        vpu = v / self.v_nom
        self.i_ref = 0.0
        if self.mode == "charge" and self.soc < self.soc_max:
            i_chg = self.pi_cv.step(self.v_cv - self.v_in(), dt)
            lo, hi = self.fold
            self.i_ref = -i_chg * clamp((vpu - lo) / (hi - lo), 0.0, 1.0)
        if self.mode == "charge" and self.soc > self.soc_support:
            lo, hi = self.support
            k = clamp((hi - vpu) / (hi - lo), 0.0, 1.0)
            self.i_ref += k * self.p_max / max(self.v_in(), 1.0)


# --------------------------------------------------------------------------
# Supercapacitor
# --------------------------------------------------------------------------
class SuperCapConverter(ConverterDevice):
    """Supercapacitor bank -> bidirectional converter, for transients.

    Control chain: a stiff droop current, high-pass filtered (hp_tau) so the
    bank answers only fast changes, plus a slow loop that returns its charge
    to soc_ref -> inductor-current PI sets the duty cycle.
    soc is the stored-energy fraction (V / V_max)^2.
    """

    def __init__(self, name, node, p_max, energy_wh, soc=0.75, soc_ref=0.75,
                 v_max=400.0, esr=0.03, k_soc=2.0, hp_tau=0.5, droop=0.01,
                 soc_min=0.25, v_nom=750.0, L=1e-3, R_L=0.01, f_bw=250.0):
        i_max = 1.3 * p_max / (v_max * math.sqrt(soc_min))
        bridge = HalfBridge(L, R_L, f_bw, i_max=i_max, i_min=-i_max)
        super().__init__(name, node, v_nom, bridge)
        self.p_max, self.energy_wh = p_max, energy_wh
        self.C = 2.0 * energy_wh * 3600.0 / v_max ** 2
        self.v_max, self.esr = v_max, esr
        self.soc_ref, self.soc_min, self.k_soc = soc_ref, soc_min, k_soc
        self.hp_tau = hp_tau
        self.r_droop = droop * v_nom ** 2 / p_max
        self.v_sc = v_max * math.sqrt(soc)
        self._lp = 0.0

    @property
    def soc(self):
        return (self.v_sc / self.v_max) ** 2

    @soc.setter
    def soc(self, value):
        self.v_sc = self.v_max * math.sqrt(max(value, 0.0))

    def outer(self, t, v, dt):
        i_d = (self.v_nom - v) / self.r_droop
        self._lp += lag(dt, self.hp_tau) * (i_d - self._lp)
        i_out = (i_d - self._lp) - self.k_soc * (self.soc_ref - self.soc) * self.p_max / v
        lo = 0.0 if self.soc >= 1.0 else -self.p_max / v
        hi = 0.0 if self.soc <= self.soc_min else self.p_max / v
        self.i_ref = clamp(i_out, lo, hi) * v / max(self.v_in(), 1.0)

    def idle(self, t, dt, n, h):
        self._lp = 0.0

    def v_in(self):
        return self.v_sc - self.esr * self.bridge.i

    def integrate(self, h):
        self.v_sc = max(0.0, self.v_sc - h * self.bridge.i / self.C)

    def signals(self, row):
        super().signals(row)
        row[f"soc.{self.name}"] = self.soc


# --------------------------------------------------------------------------
# Fuel cell
# --------------------------------------------------------------------------
class FuelCellStack:
    """PEM stack polarisation curve, sized so rated power is at i_rated.

        V_cell = E0 - A ln(1 + i/i0) - r i - m exp(n i)
    (activation, ohmic and concentration losses). Hydrogen use follows
    Faraday's law: n_cells * i / (2F) mol/s.
    """

    def __init__(self, p_rated, i_rated=128.0, e0=0.95, a=0.045, i0=1.0,
                 r=0.0006, m=3e-5, n=0.045):
        self.e0, self.a, self.i0, self.r, self.m, self.nexp = e0, a, i0, r, m, n
        self.i_rated = i_rated
        self.n_cells = p_rated / (self.cell_voltage(i_rated) * i_rated)

    def cell_voltage(self, i):
        i = max(i, 0.0)
        return (self.e0 - self.a * math.log(1.0 + i / self.i0) - self.r * i
                - self.m * math.exp(min(self.nexp * i, 50.0)))

    def voltage(self, i):
        return max(self.n_cells * self.cell_voltage(i), 1.0)

    def h2_kg_per_s(self, i):
        return self.n_cells * max(i, 0.0) / (2.0 * F_FARADAY) * M_H2


class FuelCellConverter(ConverterDevice):
    """Fuel-cell stack -> unidirectional boost converter.

    Control chain: droop sets the output-power reference -> converted to a
    stack-current reference and slew-rate limited (fuel and air delivery
    cannot follow fast steps) -> inductor-current PI sets the duty cycle.

    ramp : stack-current slew limit (A/s); default 20 % of rated per second.
    """

    restore_voltage = True

    def __init__(self, name, node, p_max, v_nom=750.0, droop=0.05, ramp=None,
                 L=3e-3, R_L=0.03, f_bw=100.0, **stack_kw):
        stack = FuelCellStack(p_max, **stack_kw)
        bridge = HalfBridge(L, R_L, f_bw, i_max=1.2 * stack.i_rated, i_min=0.0)
        super().__init__(name, node, v_nom, bridge)
        self.stack = stack
        self.p_max = p_max
        self.r_droop = droop * v_nom ** 2 / p_max
        self.ramp = ramp if ramp is not None else 0.2 * stack.i_rated
        self.i_stack_ref = 0.0
        self.h2_kg = 0.0

    def outer(self, t, v, dt):
        i_out = (self.v_nom + self.dv_sec - v) / self.r_droop + self.p_bias / v
        i_out = clamp(i_out, 0.0, self.p_max / v)
        target = clamp(i_out * v / self.v_in(), 0.0, 1.1 * self.stack.i_rated)
        s = self.ramp * dt
        self.i_stack_ref = clamp(target, self.i_stack_ref - s, self.i_stack_ref + s)
        self.i_ref = self.i_stack_ref

    def idle(self, t, dt, n, h):
        self.i_stack_ref = 0.0

    def v_in(self):
        return self.stack.voltage(self.bridge.i)

    def integrate(self, h):
        self.h2_kg += self.stack.h2_kg_per_s(self.bridge.i) * h

    def signals(self, row):
        super().signals(row)
        row[f"h2_kg.{self.name}"] = self.h2_kg


# --------------------------------------------------------------------------
# Wind
# --------------------------------------------------------------------------
def cp(lam, beta):
    """Power coefficient Cp(lambda, beta), the standard empirical curve."""
    if lam <= 0.0:
        return 0.0
    inv = 1.0 / (lam + 0.08 * beta) - 0.035 / (beta ** 3 + 1.0)
    return max(0.0, 0.5176 * (116.0 * inv - 0.4 * beta - 5.0) * math.exp(-21.0 * inv) + 0.0068 * lam)


_lams = np.linspace(2.0, 14.0, 2401)
_cps = [cp(x, 0.0) for x in _lams]
LAMBDA_OPT = float(_lams[int(np.argmax(_cps))])
CP_MAX = float(max(_cps))


class WindConverter(ConverterDevice):
    """Wind turbine (direct-drive PMSG + diode rectifier) -> boost converter.

    Rotor: J dw/dt = T_aero - T_gen, with T_aero from Cp(lambda, beta).
    Control chain:
      below rated  optimal-torque MPPT, T_ref = k_opt * w^2, which holds the
                   tip-speed ratio at its optimum
      above rated  torque capped at rated power; a pitch PI limits rotor speed
    -> generator current reference T_ref / k_e -> inductor-current PI.

    wind_speed : m/s, a number, (t, value) points, or a callable
    turbulence : turbulence intensity (0.1 = 10 %); 0 for steady wind
    """

    def __init__(self, name, node, p_rated, wind_speed=11.0, turbulence=0.0, seed=2,
                 v_rated=12.0, inertia_h=1.0, v_dc_rated=400.0, v_nom=750.0,
                 L=3e-3, R_L=0.03, f_bw=100.0, v_curt=(1.05, 1.10),
                 pitch_max=30.0, pitch_rate=8.0):
        self.area = p_rated / (0.5 * RHO_AIR * CP_MAX * v_rated ** 3)
        self.radius = math.sqrt(self.area / math.pi)
        self.w_rated = LAMBDA_OPT * v_rated / self.radius
        self.k_e = v_dc_rated / self.w_rated
        self.k_opt = 0.5 * RHO_AIR * math.pi * self.radius ** 5 * CP_MAX / LAMBDA_OPT ** 3
        self.J = 2.0 * inertia_h * p_rated / self.w_rated ** 2
        bridge = HalfBridge(L, R_L, f_bw, i_max=1.3 * p_rated / v_dc_rated, i_min=0.0)
        super().__init__(name, node, v_nom, bridge)
        self.p_rated = p_rated
        w = as_profile(wind_speed)
        self.wind = Turbulent(w, turbulence, seed=seed) if turbulence > 0 else w
        self.v_curt = v_curt
        self.curtail = 1.0
        self.pi_pitch = PI(4.0, 8.0, 0.0, pitch_max)
        self.pitch_rate = pitch_rate
        self.beta = 0.0
        self.vw = self.wind(0.0)
        self.w = clamp(LAMBDA_OPT * self.vw / self.radius, 0.1 * self.w_rated, self.w_rated)
        self.avail = 0.0

    def _pitch(self, dt):
        b = self.pi_pitch.step(self.w - self.w_rated, dt)
        s = self.pitch_rate * dt
        self.beta = clamp(b, self.beta - s, self.beta + s)

    def outer(self, t, v, dt):
        self.vw = self.wind(t)
        self._pitch(dt)
        lo, hi = self.v_curt
        k = clamp((hi - v / self.v_nom) / (hi - lo), 0.0, 1.0)
        p_cap = self.p_rated * k * self.curtail
        torque = min(self.k_opt * self.w ** 2, p_cap / max(self.w, 1e-3))
        self.i_ref = torque / self.k_e
        self.avail = min(self.p_rated, 0.5 * RHO_AIR * self.area * CP_MAX * self.vw ** 3)

    def idle(self, t, dt, n, h):
        self.vw = self.wind(t)
        self._pitch(dt)
        for _ in range(n):
            self.integrate(h)

    def v_in(self):
        return self.k_e * self.w

    def integrate(self, h):
        vw = max(self.vw, 0.1)
        p_aero = 0.5 * RHO_AIR * self.area * cp(self.w * self.radius / vw, self.beta) * vw ** 3
        t_aero = p_aero / max(self.w, 0.5)
        t_gen = self.k_e * self.bridge.i
        self.w = max(0.0, self.w + h * (t_aero - t_gen) / self.J)

    def signals(self, row):
        super().signals(row)
        row[f"avail.{self.name}"] = self.avail
        row[f"wind.{self.name}"] = self.vw
        row[f"rpm.{self.name}"] = self.w * 60.0 / (2.0 * math.pi)
        row[f"pitch.{self.name}"] = self.beta


# --------------------------------------------------------------------------
# Available-power profiles for the ideal (no-converter) models
# --------------------------------------------------------------------------
class PVAvail:
    """Ideal-model PV power: p_stc * G / 1000."""

    def __init__(self, irradiance, p_stc):
        self.irradiance, self.p_stc = irradiance, p_stc

    def __call__(self, t):
        return self.p_stc * self.irradiance(t) / 1000.0


class WindAvail:
    """Ideal-model wind power: p_rated * min(1, (v / v_rated)^3)."""

    def __init__(self, wind, p_rated, v_rated=12.0):
        self.wind, self.p_rated, self.v_rated = wind, p_rated, v_rated

    def __call__(self, t):
        return self.p_rated * min(1.0, (self.wind(t) / self.v_rated) ** 3)
