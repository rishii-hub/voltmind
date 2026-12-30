"""Schemdraw SVG rendering for the 11 template classes.

Diagrams are template-drawn (deterministic), labeled with the actual
designed component values. Optional dependency: `ui` extra.
"""

from __future__ import annotations


def _eng(value: float, unit: str) -> str:
    for scale, prefix in [(1e6, "M"), (1e3, "k"), (1, ""),
                          (1e-3, "m"), (1e-6, "u"), (1e-9, "n")]:
        if abs(value) >= scale:
            return f"{value / scale:.3g}{prefix}{unit}"
    return f"{value:.3g}{unit}"


def _r(v: float) -> str:
    return _eng(v, "ohm")


def _c(v: float) -> str:
    return _eng(v, "F")


def draw_svg(class_name: str, params: dict[str, float]) -> bytes:
    import schemdraw
    import schemdraw.elements as elm

    p = params
    d = schemdraw.Drawing(show=False)
    d.config(fontsize=11)

    if class_name == "voltage_divider":
        d += elm.SourceV().up().label(f"{p['vin']:.3g}V")
        d += elm.Resistor().right().label(f"R1 {_r(p['r1'])}")
        d += elm.Dot().label("out", loc="top")
        d += elm.Resistor().down().label(f"R2 {_r(p['r2'])}")
        d += elm.Line().left()
        d += elm.Ground()
    elif class_name in ("rc_lpf", "rc_hpf"):
        first = elm.Resistor if class_name == "rc_lpf" else elm.Capacitor
        second = elm.Capacitor if class_name == "rc_lpf" else elm.Resistor
        fl = f"R {_r(p['r'])}" if class_name == "rc_lpf" else f"C {_c(p['c'])}"
        sl = f"C {_c(p['c'])}" if class_name == "rc_lpf" else f"R {_r(p['r'])}"
        d += elm.SourceSin().up().label("Vin")
        d += first().right().label(fl)
        d += elm.Dot().label("out", loc="top")
        d += second().down().label(sl)
        d += elm.Line().left()
        d += elm.Ground()
    elif class_name in ("inverting_opamp", "noninverting_opamp",
                        "opamp_integrator"):
        d += elm.Opamp().label(class_name.replace("_", " "))
        if class_name == "inverting_opamp":
            labels = f"Rin {_r(p['rin'])}  Rf {_r(p['rf'])}"
        elif class_name == "noninverting_opamp":
            labels = f"R1 {_r(p['r1'])}  Rf {_r(p['rf'])}"
        else:
            labels = f"R {_r(p['r'])}  C {_c(p['c'])}"
        d += elm.Label().at((0, -2.2)).label(labels)
    elif class_name == "ce_bjt":
        d += elm.BjtNpn().label("Q1")
        d += elm.Label().at((0, -2.2)).label(
            f"Vcc {p['vcc']:.3g}V  Rc {_r(p['rc'])}  Re {_r(p['re'])}")
    elif class_name in ("half_wave_rectifier", "full_wave_rectifier"):
        d += elm.SourceSin().up().label(f"{p['vm']:.3g}Vpk")
        d += elm.Diode().right().label(
            "bridge" if class_name.startswith("full") else "D1")
        d += elm.Dot().label("out", loc="top")
        d += elm.Capacitor().down().label(f"C {_c(p['c'])}")
        d += elm.Line().left()
        d += elm.Ground()
        d += elm.Label().at((3.2, -1)).label(f"RL {_r(p['rl'])}")
    elif class_name == "zener_regulator":
        d += elm.SourceV().up().label(f"{p['vin']:.3g}V")
        d += elm.Resistor().right().label(f"Rs {_r(p['rs'])}")
        d += elm.Dot().label("out", loc="top")
        d += elm.Zener().down().reverse().label(f"Vz {p['vz']:.3g}V")
        d += elm.Line().left()
        d += elm.Ground()
        d += elm.Label().at((3.2, -1)).label(f"RL {_r(p['rl'])}")
    elif class_name == "astable_555":
        d += elm.Ic555().label("NE555")
        d += elm.Label().at((0, -2.6)).label(
            f"Vcc {p['vcc']:.3g}V  RA {_r(p['ra'])}  "
            f"RB {_r(p['rb'])}  C {_c(p['c'])}")
    elif class_name in ("sallen_key_lpf", "summing_opamp",
                        "opamp_differentiator", "schmitt_trigger",
                        "emitter_follower"):
        if class_name == "emitter_follower":
            d += elm.BjtNpn().label("Q1")
        else:
            d += elm.Opamp().label(class_name.replace("_", " "))
        labels = "  ".join(
            f"{k} {_r(v) if k.startswith('r') else _c(v) if k == 'c' else format(v, '.3g') + 'V'}"
            for k, v in p.items())
        d += elm.Label().at((0, -2.2)).label(labels)
    else:
        raise ValueError(f"no schematic for {class_name!r}")
    return d.get_imagedata("svg")
