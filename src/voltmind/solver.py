"""Deterministic unit-aware solver (Gate 3).

The LLM never does arithmetic: it picks a formula and fills
parameters; this module computes with Pint units and returns a step
trace the LLM narrates. Dimensional mismatches are hard errors.
SymPy backs symbolic solving and nodal-analysis linear systems.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pint

ureg = pint.UnitRegistry()
Q = ureg.Quantity


class SolverError(ValueError):
    pass


@dataclass(frozen=True)
class SolveResult:
    formula: str
    value: pint.Quantity
    steps: list[str]

    def formatted(self, unit: str | None = None, sig: int = 4) -> str:
        q = self.value.to(unit) if unit else self.value.to_compact()
        return f"{q.magnitude:.{sig}g} {q.units:~}"


# ---------------------------------------------------------------- parsing

_PREFIXES = {
    "p": "pico", "n": "nano", "u": "micro", "µ": "micro", "μ": "micro",
    "m": "milli", "k": "kilo", "K": "kilo", "M": "mega", "G": "giga",
}
_UNITS = {
    "Ω": "ohm", "ohm": "ohm", "ohms": "ohm", "Ω".lower(): "ohm",
    "f": "farad", "h": "henry", "v": "volt", "a": "ampere",
    "hz": "hertz", "w": "watt", "s": "second", "db": "decibel",
}
_QTY_RE = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([pnuµμmkKMG]?)\s*"
    r"(Ω|ohms?|farads?|henrys?|volts?|amperes?|hertz|watts?|seconds?|"
    r"[FfHhVvAaWwSs]|Hz|hz|dB|db)\s*$"
)


def parse_quantity(text: str) -> pint.Quantity:
    """Parse '10kΩ', '4.7µF', '100nF', '20dB', '5V', '1MHz' etc."""
    m = _QTY_RE.match(text)
    if not m:
        raise SolverError(f"cannot parse quantity: {text!r}")
    number, prefix, unit = m.groups()
    unit_key = unit.lower()
    base = _UNITS.get(unit_key) or _UNITS.get(unit) or unit_key.rstrip("s")
    if base not in {"ohm", "farad", "henry", "volt", "ampere", "hertz",
                    "watt", "second", "decibel"}:
        raise SolverError(f"unknown unit in {text!r}: {unit!r}")
    unit_name = (_PREFIXES[prefix] if prefix else "") + base
    return Q(float(number), unit_name)


def _expect(q: pint.Quantity, unit: str, name: str) -> pint.Quantity:
    try:
        return q.to(unit)
    except pint.DimensionalityError as exc:
        raise SolverError(
            f"{name} must be in {unit}, got {q.units:~}"
        ) from exc


def _result(formula: str, value: pint.Quantity, steps: list[str]) -> SolveResult:
    return SolveResult(formula=formula, value=value, steps=steps)


# ---------------------------------------------------------------- formulas

def voltage_divider(vin: pint.Quantity, r1: pint.Quantity,
                    r2: pint.Quantity) -> SolveResult:
    vin = _expect(vin, "volt", "vin")
    r1 = _expect(r1, "ohm", "r1")
    r2 = _expect(r2, "ohm", "r2")
    vout = vin * r2 / (r1 + r2)
    return _result("Vout = Vin * R2/(R1+R2)", vout.to("volt"), [
        f"R1+R2 = {(r1 + r2).to_compact():~}",
        f"ratio R2/(R1+R2) = {(r2 / (r1 + r2)).magnitude:.4g}",
        f"Vout = {vout.to('volt').magnitude:.4g} V",
    ])


def rc_cutoff(r: pint.Quantity, c: pint.Quantity) -> SolveResult:
    r = _expect(r, "ohm", "r")
    c = _expect(c, "farad", "c")
    fc = 1.0 / (2 * math.pi * r * c)
    return _result("fc = 1/(2*pi*R*C)", fc.to("hertz"), [
        f"tau = R*C = {(r * c).to_compact():~}",
        f"fc = {fc.to('hertz').magnitude:.4g} Hz",
    ])


def rl_cutoff(r: pint.Quantity, l: pint.Quantity) -> SolveResult:
    r = _expect(r, "ohm", "r")
    l = _expect(l, "henry", "l")
    fc = r / (2 * math.pi * l)
    return _result("fc = R/(2*pi*L)", fc.to("hertz"), [
        f"fc = {fc.to('hertz').magnitude:.4g} Hz",
    ])


def series_impedance(r: pint.Quantity, l: pint.Quantity, c: pint.Quantity,
                     f: pint.Quantity) -> SolveResult:
    r = _expect(r, "ohm", "r").magnitude
    l = _expect(l, "henry", "l").magnitude
    c = _expect(c, "farad", "c").magnitude
    f = _expect(f, "hertz", "f").magnitude
    xl = 2 * math.pi * f * l
    xc = 1.0 / (2 * math.pi * f * c)
    z = complex(r, xl - xc)
    return _result("Z = R + j(XL-XC)", Q(z, "ohm"), [
        f"XL = 2*pi*f*L = {xl:.4g} ohm",
        f"XC = 1/(2*pi*f*C) = {xc:.4g} ohm",
        f"Z = {z.real:.4g} {'+' if z.imag >= 0 else '-'} "
        f"j{abs(z.imag):.4g} ohm, |Z| = {abs(z):.4g} ohm, "
        f"phase = {math.degrees(math.atan2(z.imag, z.real)):.4g} deg",
    ])


def parallel_resistance(*rs: pint.Quantity) -> SolveResult:
    if not rs:
        raise SolverError("at least one resistor required")
    vals = [_expect(r, "ohm", "r").magnitude for r in rs]
    req = 1.0 / sum(1.0 / v for v in vals)
    return _result("1/Req = sum(1/Ri)", Q(req, "ohm"), [
        f"Req = {req:.4g} ohm",
    ])


def opamp_inverting_gain(rf: pint.Quantity, rin: pint.Quantity) -> SolveResult:
    rf = _expect(rf, "ohm", "rf")
    rin = _expect(rin, "ohm", "rin")
    gain = -(rf / rin)
    return _result("Av = -Rf/Rin", gain.to("dimensionless"), [
        f"Av = {gain.magnitude:.4g} "
        f"({20 * math.log10(abs(gain.magnitude)):.4g} dB)",
    ])


def opamp_noninverting_gain(rf: pint.Quantity,
                            r1: pint.Quantity) -> SolveResult:
    rf = _expect(rf, "ohm", "rf")
    r1 = _expect(r1, "ohm", "r1")
    gain = 1 + rf / r1
    return _result("Av = 1 + Rf/R1", gain.to("dimensionless"), [
        f"Av = {gain.magnitude:.4g} "
        f"({20 * math.log10(gain.magnitude):.4g} dB)",
    ])


def gain_db(ratio: float) -> SolveResult:
    if ratio <= 0:
        raise SolverError("gain ratio must be positive")
    db = 20 * math.log10(ratio)
    return _result("dB = 20*log10(Av)", Q(db, "decibel"), [
        f"{ratio:.4g} -> {db:.4g} dB",
    ])


def ratio_from_db(db: float) -> SolveResult:
    ratio = 10 ** (db / 20)
    return _result("Av = 10^(dB/20)", Q(ratio, "dimensionless"), [
        f"{db:.4g} dB -> {ratio:.4g}",
    ])


def ce_gain_approx(rc: pint.Quantity, re_: pint.Quantity) -> SolveResult:
    rc = _expect(rc, "ohm", "rc")
    re_ = _expect(re_, "ohm", "re")
    gain = -(rc / re_)
    return _result("Av ~= -Rc/Re (CE, emitter degeneration)",
                   gain.to("dimensionless"), [
                       f"Av ~= {gain.magnitude:.4g}",
                   ])


def rectifier_average(vm: pint.Quantity, full_wave: bool) -> SolveResult:
    vm = _expect(vm, "volt", "vm")
    vdc = (2 if full_wave else 1) * vm / math.pi
    kind = "full-wave" if full_wave else "half-wave"
    return _result(f"Vdc = {'2' if full_wave else '1'}*Vm/pi ({kind})",
                   vdc.to("volt"), [f"Vdc = {vdc.to('volt').magnitude:.4g} V"])


def zener_series_resistor(vin: pint.Quantity, vz: pint.Quantity,
                          iz: pint.Quantity) -> SolveResult:
    vin = _expect(vin, "volt", "vin")
    vz = _expect(vz, "volt", "vz")
    iz = _expect(iz, "ampere", "iz")
    if vin <= vz:
        raise SolverError("vin must exceed vz for a Zener regulator")
    rs = (vin - vz) / iz
    return _result("Rs = (Vin - Vz)/Iz", rs.to("ohm"), [
        f"Rs = {rs.to('ohm').magnitude:.4g} ohm",
    ])


def astable_555_frequency(ra: pint.Quantity, rb: pint.Quantity,
                          c: pint.Quantity) -> SolveResult:
    ra = _expect(ra, "ohm", "ra")
    rb = _expect(rb, "ohm", "rb")
    c = _expect(c, "farad", "c")
    f = 1.44 / ((ra + 2 * rb) * c)
    duty = (ra + rb) / (ra + 2 * rb)
    return _result("f = 1.44/((RA+2RB)*C)", f.to("hertz"), [
        f"f = {f.to('hertz').magnitude:.4g} Hz",
        f"duty cycle = {duty.magnitude * 100:.4g}%",
    ])


def lc_resonance(l: pint.Quantity, c: pint.Quantity) -> SolveResult:
    l = _expect(l, "henry", "l")
    c = _expect(c, "farad", "c")
    f0 = 1.0 / (2 * math.pi * (l * c) ** 0.5)
    return _result("f0 = 1/(2*pi*sqrt(L*C))", f0.to("hertz"), [
        f"f0 = {f0.to('hertz').magnitude:.4g} Hz",
    ])


# ---------------------------------------------------------------- sympy

def solve_for(equation: str, symbol: str) -> list[str]:
    """Solve 'fc = 1/(2*pi*R*C)' for 'C' symbolically. Returns strings."""
    import sympy

    if "=" not in equation:
        raise SolverError("equation must contain '='")
    lhs, rhs = equation.split("=", 1)
    local = {"pi": sympy.pi}
    try:
        expr = sympy.sympify(lhs, locals=local) - sympy.sympify(rhs, locals=local)
    except (sympy.SympifyError, SyntaxError, TypeError) as exc:
        raise SolverError(f"cannot parse equation: {equation!r}") from exc
    sym = sympy.Symbol(symbol)
    if sym not in expr.free_symbols:
        raise SolverError(f"symbol {symbol!r} not in equation")
    return [str(s) for s in sympy.solve(expr, sym)]


def nodal_voltages(conductance: list[list[float]],
                   currents: list[float]) -> list[float]:
    """Solve G v = i (nodal analysis) via SymPy exact rational solve."""
    import sympy

    n = len(currents)
    if len(conductance) != n or any(len(row) != n for row in conductance):
        raise SolverError("conductance matrix must be square and match currents")
    g = sympy.Matrix([[sympy.Rational(str(x)) for x in row]
                      for row in conductance])
    i = sympy.Matrix([sympy.Rational(str(x)) for x in currents])
    if g.det() == 0:
        raise SolverError("singular conductance matrix (floating node?)")
    v = g.LUsolve(i)
    return [float(x) for x in v]
