"""E-series snapping + BOM: designed values -> purchasable parts.

Resistors snap to E24, capacitors to E12 (typical lab stock). Snapping
happens before simulation, so the Verified metric is measured with
the actual parts you'd buy, not ideal values.
"""

from __future__ import annotations

import math

E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]
E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]

# param name -> (kind, refdes, description)
_PARTS: dict[str, list[tuple[str, str, str, str]]] = {
    "voltage_divider": [("r1", "R", "R1", "resistor"),
                        ("r2", "R", "R2", "resistor")],
    "rc_lpf": [("r", "R", "R1", "resistor"), ("c", "C", "C1", "capacitor")],
    "rc_hpf": [("c", "C", "C1", "capacitor"), ("r", "R", "R1", "resistor")],
    "inverting_opamp": [("rin", "R", "Rin", "resistor"),
                        ("rf", "R", "Rf", "resistor")],
    "noninverting_opamp": [("r1", "R", "R1", "resistor"),
                           ("rf", "R", "Rf", "resistor")],
    "opamp_integrator": [("r", "R", "R1", "resistor"),
                         ("c", "C", "C1", "capacitor")],
    "ce_bjt": [("rc", "R", "Rc", "resistor"), ("re", "R", "Re", "resistor")],
    "half_wave_rectifier": [("rl", "R", "RL", "resistor"),
                            ("c", "C", "C1", "capacitor")],
    "full_wave_rectifier": [("rl", "R", "RL", "resistor"),
                            ("c", "C", "C1", "capacitor")],
    "zener_regulator": [("rs", "R", "Rs", "resistor"),
                        ("rl", "R", "RL", "resistor")],
    "sallen_key_lpf": [("r", "R", "R1/R2", "resistor x2"),
                       ("c", "C", "C2 (C1 = 2x)", "capacitor")],
    "summing_opamp": [("rin", "R", "Rin1/Rin2", "resistor x2"),
                      ("rf", "R", "Rf", "resistor")],
    "opamp_differentiator": [("r", "R", "Rf", "resistor"),
                             ("c", "C", "C1", "capacitor")],
    "schmitt_trigger": [("r1", "R", "R1", "resistor"),
                        ("r2", "R", "R2", "resistor")],
    "emitter_follower": [("re", "R", "Re", "resistor")],
    "astable_555": [("ra", "R", "RA", "resistor"),
                    ("rb", "R", "RB", "resistor"),
                    ("c", "C", "C1", "capacitor")],
}

_FIXED_PARTS: dict[str, list[str]] = {
    "inverting_opamp": ["U1 op-amp (e.g. LM741/TL071)"],
    "noninverting_opamp": ["U1 op-amp (e.g. LM741/TL071)"],
    "opamp_integrator": ["U1 op-amp (e.g. LM741/TL071)"],
    "ce_bjt": ["Q1 NPN BJT (e.g. BC547/2N2222)",
               "Rb1 100kohm, Rb2 12kohm (bias divider)",
               "C1/C2 10uF coupling capacitors"],
    "half_wave_rectifier": ["D1 diode (e.g. 1N4148/1N4007)"],
    "full_wave_rectifier": ["D1-D4 bridge diodes (e.g. 1N4007 x4)"],
    "zener_regulator": [],  # zener added from vz below
    "sallen_key_lpf": ["U1 op-amp (e.g. TL071)"],
    "summing_opamp": ["U1 op-amp (e.g. LM741/TL071)"],
    "opamp_differentiator": ["U1 op-amp (e.g. LM741/TL071)"],
    "schmitt_trigger": ["U1 op-amp/comparator (e.g. LM311)"],
    "emitter_follower": ["Q1 NPN BJT (e.g. BC547/2N2222)",
                         "Rb1/Rb2 100kohm bias divider",
                         "C1/C2 10uF coupling capacitors"],
    "astable_555": ["U1 NE555 timer", "Cctl 10nF control capacitor"],
}


def snap(value: float, series: list[float]) -> float:
    if value <= 0:
        return value
    decade = math.floor(math.log10(value))
    mantissa = value / 10 ** decade
    candidates = series + [10.0]
    best = min(candidates, key=lambda s: abs(math.log(s / mantissa)))
    return best * 10 ** decade


def eng(value: float, unit: str) -> str:
    for scale, prefix in [(1e6, "M"), (1e3, "k"), (1, ""),
                          (1e-3, "m"), (1e-6, "u"), (1e-9, "n"),
                          (1e-12, "p")]:
        if abs(value) >= scale:
            return f"{value / scale:.3g}{prefix}{unit}"
    return f"{value:.3g}{unit}"


def snap_params(class_name: str,
                params: dict[str, float]) -> dict[str, float]:
    out = dict(params)
    for name, kind, _ref, _desc in _PARTS.get(class_name, []):
        if name in out:
            out[name] = snap(out[name], E24 if kind == "R" else E12)
    return out


def bom(class_name: str, params: dict[str, float]) -> list[str]:
    lines = []
    for name, kind, ref, desc in _PARTS.get(class_name, []):
        if name in params:
            unit = "ohm" if kind == "R" else "F"
            series = "E24" if kind == "R" else "E12"
            lines.append(f"{ref} {desc} {eng(params[name], unit)} ({series})")
    if class_name == "zener_regulator":
        lines.append(f"D1 zener diode {params['vz']:.3g}V")
    lines.extend(_FIXED_PARTS.get(class_name, []))
    return lines
