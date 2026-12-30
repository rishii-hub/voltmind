"""Template compiler for the 11 v1 circuit classes (Gate 5 step 1).

The LLM selects a class and fills JSON parameters; this module
validates them (names, ranges, units via solver.parse_quantity) and
deterministically emits the netlist. Every deck carries an explicit
output directive (batch ngspice refuses to run without one) and must
pass sanitize() + lint_ir() before simulation.

Each template also knows its spec metric: expected value from theory
(solver formulas) and how to measure it from ngspice stdout, so a
simulation result is verified, not just produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from . import sim_output
from .solver import Q, parse_quantity


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class Param:
    name: str
    unit: str
    default: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class Template:
    name: str
    params: tuple[Param, ...]
    build: Callable[[dict[str, float]], str]
    metric: str
    expected: Callable[[dict[str, float]], float]
    measure: Callable[[str, dict[str, float]], float]
    tolerance: float = 0.05  # relative


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def validate_params(template: Template, raw: dict) -> dict[str, float]:
    """Coerce LLM-supplied params (numbers or '10kΩ' strings) to SI floats."""
    known = {p.name: p for p in template.params}
    unknown = set(raw) - set(known)
    if unknown:
        raise TemplateError(
            f"{template.name}: unknown params {sorted(unknown)}; "
            f"known: {sorted(known)}")
    out: dict[str, float] = {}
    for p in template.params:
        value = raw.get(p.name, p.default)
        if isinstance(value, str):
            try:
                value = parse_quantity(value).to(p.unit).magnitude
            except Exception as exc:
                raise TemplateError(
                    f"{template.name}.{p.name}: bad value {value!r} ({exc})"
                ) from exc
        value = float(value)
        if not (p.minimum <= value <= p.maximum):
            raise TemplateError(
                f"{template.name}.{p.name}={value:g} {p.unit} outside "
                f"[{p.minimum:g}, {p.maximum:g}]")
        out[p.name] = value
    return out


# ------------------------------------------------------------------ decks

def _divider(p):
    return f"""Voltage divider
V1 in 0 DC {_fmt(p['vin'])}
R1 in out {_fmt(p['r1'])}
R2 out 0 {_fmt(p['r2'])}
.op
.control
run
print v(out)
.endc
.end
"""


def _rc_lpf(p):
    return f"""RC low-pass filter
V1 in 0 DC 0 AC 1
R1 in out {_fmt(p['r'])}
C1 out 0 {_fmt(p['c'])}
.ac dec 20 1 1meg
.print ac vm(out) vp(out)
.end
"""


def _rc_hpf(p):
    return f"""RC high-pass filter
V1 in 0 DC 0 AC 1
C1 in out {_fmt(p['c'])}
R1 out 0 {_fmt(p['r'])}
.ac dec 20 1 1meg
.print ac vm(out) vp(out)
.end
"""


_OPAMP = "E1 out 0 0 vm 100000\n"


def _inverting(p):
    return f"""Inverting op-amp amplifier
V1 in 0 DC 0 AC 1
Rin in vm {_fmt(p['rin'])}
Rf out vm {_fmt(p['rf'])}
{_OPAMP}.ac dec 10 1 100k
.print ac vm(out) vp(out)
.end
"""


def _noninverting(p):
    return f"""Non-inverting op-amp amplifier
V1 vp 0 DC 0 AC 1
R1 vm 0 {_fmt(p['r1'])}
Rf out vm {_fmt(p['rf'])}
E1 out 0 vp vm 100000
.ac dec 10 1 100k
.print ac vm(out) vp(out)
.end
"""


def _integrator(p):
    return f"""Op-amp integrator
V1 in 0 DC 0 AC 1
R1 in vm {_fmt(p['r'])}
C1 out vm {_fmt(p['c'])}
Rf out vm 1meg
{_OPAMP}.ac dec 20 1 100k
.print ac vm(out) vp(out)
.end
"""


def _ce_bjt(p):
    return f"""Common-emitter BJT amplifier
Vcc vcc 0 DC {_fmt(p['vcc'])}
V1 in 0 DC 0 AC 1
C1 in base 10u
Rb1 vcc base 100k
Rb2 base 0 12k
Rc vcc coll {_fmt(p['rc'])}
Re emit 0 {_fmt(p['re'])}
Q1 coll base emit QN
C2 coll out 10u
Rl out 0 10k
.model QN NPN(IS=1e-14 BF=100 VAF=100)
.ac dec 10 10 1meg
.print ac vm(out) vp(out)
.end
"""


_DIODE = ".model D1N4148 D(IS=2.52e-9 RS=0.568 N=1.752 BV=100 IBV=1e-10)\n"


def _half_wave(p):
    return f"""Half-wave rectifier
V1 in 0 SIN(0 {_fmt(p['vm'])} {_fmt(p['freq'])})
D1 in out D1N4148
R1 out 0 {_fmt(p['rl'])}
C1 out 0 {_fmt(p['c'])}
{_DIODE}.tran 20u 100m 0 20u
.print tran v(out)
.end
"""


def _full_wave(p):
    return f"""Full-wave bridge rectifier
V1 a b SIN(0 {_fmt(p['vm'])} {_fmt(p['freq'])})
D1 a out D1N4148
D2 b out D1N4148
D3 0 a D1N4148
D4 0 b D1N4148
R1 out 0 {_fmt(p['rl'])}
C1 out 0 {_fmt(p['c'])}
{_DIODE}.tran 20u 100m 0 20u
.print tran v(out)
.end
"""


def _zener(p):
    return f"""Zener regulator
V1 in 0 DC {_fmt(p['vin'])}
Rs in out {_fmt(p['rs'])}
D1 0 out DZ
Rl out 0 {_fmt(p['rl'])}
.model DZ D(IS=1e-14 BV={_fmt(p['vz'])} IBV=5m RS=5)
.op
.control
run
print v(out)
.endc
.end
"""


_NE555 = """* Behavioral NE555: divider refs, comparators, SR latch, discharge switch
.subckt NE555 vcc gnd out dis thr trg rst ctl
Ra vcc refhi 5k
Rb refhi reflo 5k
Rc reflo gnd 5k
Bset set gnd V={0.5+0.5*tanh((V(reflo)-V(trg))*20)}
Breset reset gnd V={0.5+0.5*tanh((V(thr)-V(refhi))*20)}
Clatch latch gnd 10n IC=0
Blatch gnd latch I={(V(set)-V(reset))*0.001}
Dclamp1 latch vcc DCLAMP
Dclamp2 gnd latch DCLAMP
Bout out gnd V={V(vcc)*(0.5+0.5*tanh(V(latch)*2))}
Binv inv gnd V={V(vcc)-V(out)}
Sdis dis gnd inv gnd SWDIS
.model DCLAMP D(IS=1e-14 RS=1)
.model SWDIS SW(VT=2.5 VH=0.5 RON=10 ROFF=1e9)
.ends
"""


def _astable_555(p):
    return f"""Astable 555 timer
Vcc vcc 0 DC {_fmt(p['vcc'])}
RA vcc dis {_fmt(p['ra'])}
RB dis thr {_fmt(p['rb'])}
C1 thr 0 {_fmt(p['c'])} IC=0
Cctl ctl 0 10n
X1 vcc 0 out dis thr thr vcc ctl NE555
Rl out 0 10k
{_NE555}.tran 5u 30m 0 5u UIC
.print tran v(out)
.end
"""


def _sallen_key(p):
    return f"""Sallen-Key low-pass filter
V1 in 0 DC 0 AC 1
R1 in n1 {_fmt(p['r'])}
R2 n1 vp {_fmt(p['r'])}
C1 n1 out {_fmt(2 * p['c'])}
C2 vp 0 {_fmt(p['c'])}
E1 out 0 vp out 100000
.ac dec 20 1 1meg
.print ac vm(out) vp(out)
.end
"""


def _summing(p):
    return f"""Summing op-amp amplifier
V1 in1 0 DC 0 AC 1
V2 in2 0 DC 0
Rin1 in1 vm {_fmt(p['rin'])}
Rin2 in2 vm {_fmt(p['rin'])}
Rf out vm {_fmt(p['rf'])}
{_OPAMP}.ac dec 10 1 100k
.print ac vm(out) vp(out)
.end
"""


def _differentiator(p):
    return f"""Op-amp differentiator
V1 in 0 DC 0 AC 1
C1 in vm {_fmt(p['c'])}
Rf out vm {_fmt(p['r'])}
{_OPAMP}.ac dec 20 1 100k
.print ac vm(out) vp(out)
.end
"""


def _schmitt(p):
    return f"""Non-inverting Schmitt trigger
V1 in 0 SIN(0 {_fmt(p['vsat'])} 100)
R1 in vp {_fmt(p['r1'])}
R2 out vp {_fmt(p['r2'])}
Bout out 0 V={{{_fmt(p['vsat'])}*tanh(V(vp)*100)}}
Rl out 0 10k
.tran 20u 30m 0 20u
.print tran v(in) v(out)
.end
"""


def _emitter_follower(p):
    return f"""Emitter follower
Vcc vcc 0 DC {_fmt(p['vcc'])}
V1 in 0 DC 0 AC 1
C1 in base 10u
Rb1 vcc base 100k
Rb2 base 0 100k
Q1 vcc base emit QN
Re emit 0 {_fmt(p['re'])}
C2 emit out 10u
Rl out 0 10k
.model QN NPN(IS=1e-14 BF=100 VAF=100)
.ac dec 10 10 1meg
.print ac vm(out) vp(out)
.end
"""


def _hysteresis_width(stdout, p):
    rows = sim_output.parse_table(stdout)
    thresholds = []
    for (x0, vin0, vout0), (x1, vin1, vout1) in zip(rows, rows[1:]):
        if vout0 == 0 or (vout0 < 0) != (vout1 < 0):
            if x0 > 0.005:  # skip startup transient
                thresholds.append(abs(vin1))
    if len(thresholds) < 2:
        raise ValueError("no Schmitt switching observed")
    return 2 * sum(thresholds) / len(thresholds)


# ---------------------------------------------------------------- registry

_R = lambda n, d: Param(n, "ohm", d, 1.0, 1e7)          # noqa: E731
_C = lambda n, d: Param(n, "farad", d, 1e-12, 1e-2)     # noqa: E731
_V = lambda n, d: Param(n, "volt", d, 0.1, 100.0)       # noqa: E731


def _ac_gain_at(stdout, freq):
    return sim_output.value_at_x(sim_output.parse_table(stdout), freq)


TEMPLATES: dict[str, Template] = {}


def _register(t: Template) -> None:
    TEMPLATES[t.name] = t


_register(Template(
    "voltage_divider", (_V("vin", 10), _R("r1", 10e3), _R("r2", 10e3)),
    _divider, "vout",
    lambda p: p["vin"] * p["r2"] / (p["r1"] + p["r2"]),
    lambda out, p: sim_output.parse_scalar(out, "v(out)"),
    tolerance=0.01))
_register(Template(
    "rc_lpf", (_R("r", 10e3), _C("c", 100e-9)),
    _rc_lpf, "fc",
    lambda p: 1 / (2 * math.pi * p["r"] * p["c"]),
    lambda out, p: sim_output.cutoff_frequency(
        sim_output.parse_table(out), lowpass=True)))
_register(Template(
    "rc_hpf", (_R("r", 10e3), _C("c", 100e-9)),
    _rc_hpf, "fc",
    lambda p: 1 / (2 * math.pi * p["r"] * p["c"]),
    lambda out, p: sim_output.cutoff_frequency(
        sim_output.parse_table(out), lowpass=False)))
_register(Template(
    "inverting_opamp", (_R("rin", 10e3), _R("rf", 100e3)),
    _inverting, "gain",
    lambda p: p["rf"] / p["rin"],
    lambda out, p: _ac_gain_at(out, 10)))
_register(Template(
    "noninverting_opamp", (_R("r1", 10e3), _R("rf", 90e3)),
    _noninverting, "gain",
    lambda p: 1 + p["rf"] / p["r1"],
    lambda out, p: _ac_gain_at(out, 10)))
_register(Template(
    "opamp_integrator", (_R("r", 10e3), _C("c", 100e-9)),
    _integrator, "gain_at_159hz",
    lambda p: 1 / (2 * math.pi * 159.15 * p["r"] * p["c"]),
    lambda out, p: _ac_gain_at(out, 159.15),
    tolerance=0.1))
_register(Template(
    "ce_bjt", (_V("vcc", 12), _R("rc", 4.7e3), _R("re", 470)),
    _ce_bjt, "gain",
    lambda p: (p["rc"] * 10e3 / (p["rc"] + 10e3)) / (p["re"] + 10),
    lambda out, p: _ac_gain_at(out, 10e3),
    tolerance=0.35))  # bias-dependent re'; loose check
_register(Template(
    "half_wave_rectifier",
    (_V("vm", 10), Param("freq", "hertz", 50, 1, 1e5),
     _R("rl", 10e3), _C("c", 100e-6)),
    _half_wave, "vdc",
    lambda p: p["vm"] - 0.7,
    lambda out, p: sim_output.average_after(
        sim_output.parse_table(out), 0.08),
    tolerance=0.15))
_register(Template(
    "full_wave_rectifier",
    (_V("vm", 10), Param("freq", "hertz", 50, 1, 1e5),
     _R("rl", 10e3), _C("c", 100e-6)),
    _full_wave, "vdc",
    lambda p: p["vm"] - 1.4,
    lambda out, p: sim_output.average_after(
        sim_output.parse_table(out), 0.08),
    tolerance=0.15))
_register(Template(
    "zener_regulator",
    (_V("vin", 12), _V("vz", 5.1), _R("rs", 470), _R("rl", 10e3)),
    _zener, "vout",
    lambda p: p["vz"],
    lambda out, p: sim_output.parse_scalar(out, "v(out)"),
    tolerance=0.1))
_register(Template(
    "astable_555",
    (_V("vcc", 5), _R("ra", 1e3), _R("rb", 10e3), _C("c", 100e-9)),
    _astable_555, "frequency",
    lambda p: 1.44 / ((p["ra"] + 2 * p["rb"]) * p["c"]),
    lambda out, p: sim_output.oscillation_frequency(
        sim_output.parse_table(out)),
    tolerance=0.15))

_register(Template(
    "sallen_key_lpf", (_R("r", 10e3), _C("c", 100e-9)),
    _sallen_key, "fc",
    lambda p: 1 / (2 * math.pi * p["r"] * p["c"] * math.sqrt(2)),
    lambda out, p: sim_output.cutoff_frequency(
        sim_output.parse_table(out), lowpass=True),
    tolerance=0.1))
_register(Template(
    "summing_opamp", (_R("rin", 10e3), _R("rf", 20e3)),
    _summing, "gain",
    lambda p: p["rf"] / p["rin"],
    lambda out, p: _ac_gain_at(out, 10)))
_register(Template(
    "opamp_differentiator", (_R("r", 10e3), _C("c", 100e-9)),
    _differentiator, "gain_at_159hz",
    lambda p: 2 * math.pi * 159.15 * p["r"] * p["c"],
    lambda out, p: _ac_gain_at(out, 159.15),
    tolerance=0.1))
_register(Template(
    "schmitt_trigger", (_V("vsat", 10), _R("r1", 10e3), _R("r2", 100e3)),
    _schmitt, "hysteresis",
    lambda p: 2 * p["vsat"] * p["r1"] / p["r2"],
    _hysteresis_width,
    tolerance=0.2))
_register(Template(
    "emitter_follower", (_V("vcc", 12), _R("re", 1e3)),
    _emitter_follower, "gain",
    lambda p: (p["re"] * 10e3 / (p["re"] + 10e3)) /
              (p["re"] * 10e3 / (p["re"] + 10e3) + 25),
    lambda out, p: _ac_gain_at(out, 10e3),
    tolerance=0.1))


def build_netlist(name: str, raw_params: dict | None = None) -> tuple[str, dict[str, float]]:
    if name not in TEMPLATES:
        raise TemplateError(
            f"unknown circuit class {name!r}; known: {sorted(TEMPLATES)}")
    template = TEMPLATES[name]
    params = validate_params(template, raw_params or {})
    return template.build(params), params
