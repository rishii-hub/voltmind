"""Schemdraw SVG rendering for the 16 template classes.

Diagrams are template-drawn (deterministic) with real wiring, labeled
with the designed component values. Optional dependency: `ui` extra.
"""

from __future__ import annotations


def _eng(value: float, unit: str) -> str:
    for scale, prefix in [(1e6, "M"), (1e3, "k"), (1, ""),
                          (1e-3, "m"), (1e-6, "µ"), (1e-9, "n")]:
        if abs(value) >= scale:
            return f"{value / scale:.3g}{prefix}{unit}"
    return f"{value:.3g}{unit}"


def _r(v: float) -> str:
    return _eng(v, "Ω")


def _c(v: float) -> str:
    return _eng(v, "F")


def draw_svg(class_name: str, params: dict[str, float]) -> bytes:
    import schemdraw
    import schemdraw.elements as elm

    p = params
    d = schemdraw.Drawing(show=False)
    d.config(fontsize=11, unit=2.2)

    def line(a, b):
        d.add(elm.Line().at(a).to(b))

    def dot(at, label=None):
        e = elm.Dot().at(at)
        if label:
            e = e.label(label, loc="top")
        d.add(e)

    def ground(at):
        d.add(elm.Ground().at(at))

    def opamp(at=(0, 0)):
        return d.add(elm.Opamp().at(at))

    if class_name == "voltage_divider":
        d.add(elm.SourceV().at((0, 0)).up().label(f"{p['vin']:.3g}V"))
        d.add(elm.Resistor().right().label(f"R1 {_r(p['r1'])}"))
        dot(d.here, "out")
        d.add(elm.Resistor().down().label(f"R2 {_r(p['r2'])}"))
        line(d.here, (0, 0))
        ground((0, 0))

    elif class_name in ("rc_lpf", "rc_hpf"):
        first = elm.Resistor if class_name == "rc_lpf" else elm.Capacitor
        second = elm.Capacitor if class_name == "rc_lpf" else elm.Resistor
        fl = f"R {_r(p['r'])}" if class_name == "rc_lpf" else f"C {_c(p['c'])}"
        sl = f"C {_c(p['c'])}" if class_name == "rc_lpf" else f"R {_r(p['r'])}"
        d.add(elm.SourceSin().at((0, 0)).up().label("Vin"))
        d.add(first().right().label(fl))
        dot(d.here, "out")
        d.add(second().down().label(sl))
        line(d.here, (0, 0))
        ground((0, 0))

    elif class_name in ("inverting_opamp", "summing_opamp",
                        "opamp_integrator", "opamp_differentiator"):
        oa = opamp((4, 0))
        vm = oa.absanchors["in1"]      # inverting input (top)
        vp = oa.absanchors["in2"]      # non-inverting input (bottom)
        out = oa.absanchors["out"]
        line(vp, (vp.x, vp.y - 1.5))
        ground((vp.x, vp.y - 1.5))
        # feedback element above the op-amp
        fb_y = vm.y + 2.2
        line(vm, (vm.x, fb_y))
        line(out, (out.x, fb_y))
        dot(out, "out")
        if class_name == "opamp_integrator":
            d.add(elm.Capacitor().at((vm.x, fb_y)).to((out.x, fb_y))
                  .label(f"C {_c(p['c'])}"))
            inp = elm.Resistor().label(f"R {_r(p['r'])}")
        elif class_name == "opamp_differentiator":
            d.add(elm.Resistor().at((vm.x, fb_y)).to((out.x, fb_y))
                  .label(f"Rf {_r(p['r'])}"))
            inp = elm.Capacitor().label(f"C {_c(p['c'])}")
        else:
            d.add(elm.Resistor().at((vm.x, fb_y)).to((out.x, fb_y))
                  .label(f"Rf {_r(p['rf'])}"))
            inp = elm.Resistor().label(f"Rin {_r(p['rin'])}")
        d.add(inp.at((vm.x - 3.4, vm.y)).to(vm))
        d.add(elm.Label().at((vm.x - 3.8, vm.y)).label("Vin"))
        if class_name == "summing_opamp":
            d.add(elm.Resistor().at((vm.x - 3.4, vm.y - 2.0))
                  .to((vm.x - 0.8, vm.y - 2.0)).label(f"Rin {_r(p['rin'])}"))
            line((vm.x - 0.8, vm.y - 2.0), (vm.x - 0.8, vm.y))
            dot((vm.x - 0.8, vm.y))
            d.add(elm.Label().at((vm.x - 3.8, vm.y - 2.0)).label("V2"))

    elif class_name == "noninverting_opamp":
        oa = opamp((4, 0))
        vm, vp, out = (oa.absanchors[k] for k in ("in1", "in2", "out"))
        d.add(elm.Label().at((vp.x - 1.2, vp.y)).label("Vin"))
        line((vp.x - 0.6, vp.y), vp)
        fb_y = vm.y + 2.2
        line(vm, (vm.x, fb_y))
        line(out, (out.x, fb_y))
        dot(out, "out")
        d.add(elm.Resistor().at((vm.x, fb_y)).to((out.x, fb_y))
              .label(f"Rf {_r(p['rf'])}"))
        d.add(elm.Resistor().at(vm).to((vm.x, vm.y - 3.2))
              .label(f"R1 {_r(p['r1'])}"))
        ground((vm.x, vm.y - 3.2))

    elif class_name == "sallen_key_lpf":
        oa = opamp((7, 0))
        vm, vp, out = (oa.absanchors[k] for k in ("in1", "in2", "out"))
        n1 = (vp.x - 2.6, vp.y)
        d.add(elm.Label().at((0, vp.y)).label("Vin"))
        d.add(elm.Resistor().at((0.6, vp.y)).to(n1).label(f"R {_r(p['r'])}"))
        dot(n1)
        d.add(elm.Resistor().at(n1).to(vp).label(f"R {_r(p['r'])}"))
        d.add(elm.Capacitor().at(vp).to((vp.x, vp.y - 3.0))
              .label(f"C2 {_c(p['c'])}"))
        ground((vp.x, vp.y - 3.0))
        fb_y = out.y + 2.4
        line(out, (out.x, fb_y))
        dot(out, "out")
        d.add(elm.Capacitor().at((n1[0], fb_y)).to((out.x, fb_y))
              .label(f"C1 {_c(2 * p['c'])}"))
        line(n1, (n1[0], fb_y))
        line(vm, (vm.x, fb_y))          # unity follower feedback
        line((vm.x, fb_y), (out.x, fb_y))

    elif class_name == "schmitt_trigger":
        oa = opamp((5, 0))
        vm, vp, out = (oa.absanchors[k] for k in ("in1", "in2", "out"))
        line(vm, (vm.x, vm.y - 1.5))
        ground((vm.x, vm.y - 1.5))
        d.add(elm.Label().at((0, vp.y)).label("Vin"))
        d.add(elm.Resistor().at((0.6, vp.y)).to(vp).label(f"R1 {_r(p['r1'])}"))
        fb_y = vp.y + 3.4
        line(vp, (vp.x, fb_y))
        line(out, (out.x, fb_y))
        dot(out, "out")
        d.add(elm.Resistor().at((vp.x, fb_y)).to((out.x, fb_y))
              .label(f"R2 {_r(p['r2'])}"))
        d.add(elm.Label().at((out.x, out.y - 1.6))
              .label(f"±{p['vsat']:.3g}V saturation"))

    elif class_name in ("ce_bjt", "emitter_follower"):
        q = d.add(elm.BjtNpn().at((4, 0)).label("Q1"))
        base = q.absanchors["base"]
        coll = q.absanchors["collector"]
        emit = q.absanchors["emitter"]
        # bias divider
        d.add(elm.Resistor().at((base.x - 1.6, base.y + 3.4))
              .to((base.x - 1.6, base.y)).label("100kΩ"))
        rb2 = "12kΩ" if class_name == "ce_bjt" else "100kΩ"
        d.add(elm.Resistor().at((base.x - 1.6, base.y))
              .to((base.x - 1.6, base.y - 3.4)).label(rb2))
        line((base.x - 1.6, base.y), base)
        dot((base.x - 1.6, base.y))
        ground((base.x - 1.6, base.y - 3.4))
        line((base.x - 1.6, base.y + 3.4), (coll.x + 2.6, base.y + 3.4))
        d.add(elm.Label().at((coll.x + 2.6, base.y + 3.9))
              .label(f"Vcc {p['vcc']:.3g}V"))
        # input coupling
        d.add(elm.Capacitor().at((base.x - 4.6, base.y))
              .to((base.x - 1.6, base.y)).label("10µF"))
        d.add(elm.Label().at((base.x - 5.2, base.y)).label("Vin"))
        if class_name == "ce_bjt":
            d.add(elm.Resistor().at(coll).to((coll.x, base.y + 3.4))
                  .label(f"Rc {_r(p['rc'])}"))
            d.add(elm.Resistor().at(emit).to((emit.x, emit.y - 3.0))
                  .label(f"Re {_r(p['re'])}"))
            ground((emit.x, emit.y - 3.0))
            d.add(elm.Capacitor().at(coll).to((coll.x + 3.2, coll.y))
                  .label("10µF"))
            dot((coll.x + 3.2, coll.y), "out")
            d.add(elm.Resistor().at((coll.x + 3.2, coll.y))
                  .to((coll.x + 3.2, coll.y - 3.4)).label("RL 10kΩ"))
            ground((coll.x + 3.2, coll.y - 3.4))
        else:
            line(coll, (coll.x, base.y + 3.4))
            d.add(elm.Resistor().at(emit).to((emit.x, emit.y - 3.0))
                  .label(f"Re {_r(p['re'])}"))
            ground((emit.x, emit.y - 3.0))
            dot(emit)
            d.add(elm.Capacitor().at(emit).to((emit.x + 3.2, emit.y))
                  .label("10µF"))
            dot((emit.x + 3.2, emit.y), "out")
            d.add(elm.Resistor().at((emit.x + 3.2, emit.y))
                  .to((emit.x + 3.2, emit.y - 3.4)).label("RL 10kΩ"))
            ground((emit.x + 3.2, emit.y - 3.4))

    elif class_name in ("half_wave_rectifier", "full_wave_rectifier"):
        d.add(elm.SourceSin().at((0, 0)).up().label(f"{p['vm']:.3g}Vpk"))
        top = d.here
        if class_name == "half_wave_rectifier":
            d.add(elm.Diode().right().label("D1"))
        else:
            d.add(elm.Diode().right().label("bridge D1–D4"))
        dot(d.here, "out")
        out = d.here
        d.add(elm.Capacitor().down().label(f"C {_c(p['c'])}"))
        line(d.here, (0, 0))
        ground((0, 0))
        d.add(elm.Resistor().at((out.x + 2.6, out.y))
              .to((out.x + 2.6, 0)).label(f"RL {_r(p['rl'])}"))
        line(out, (out.x + 2.6, out.y))
        line((out.x + 2.6, 0), (0, 0))

    elif class_name == "zener_regulator":
        d.add(elm.SourceV().at((0, 0)).up().label(f"{p['vin']:.3g}V"))
        d.add(elm.Resistor().right().label(f"Rs {_r(p['rs'])}"))
        dot(d.here, "out")
        out = d.here
        d.add(elm.Zener().down().reverse().label(f"Vz {p['vz']:.3g}V"))
        line(d.here, (0, 0))
        ground((0, 0))
        d.add(elm.Resistor().at((out.x + 2.6, out.y))
              .to((out.x + 2.6, 0)).label(f"RL {_r(p['rl'])}"))
        line(out, (out.x + 2.6, out.y))
        line((out.x + 2.6, 0), (0, 0))

    elif class_name == "astable_555":
        ic = d.add(elm.Ic555().at((0, 0)))
        a = ic.absanchors
        vcc_y = a["Vcc"].y + 2.0
        gnd_y = a["GND"].y - 1.6
        # supply rail
        line(a["Vcc"], (a["Vcc"].x, vcc_y))
        line(a["RST"], (a["RST"].x, vcc_y))
        line((-3.4, vcc_y), (a["Vcc"].x, vcc_y))
        d.add(elm.Label().at((-3.4, vcc_y + 0.5))
              .label(f"Vcc {p['vcc']:.3g}V"))
        # RA: Vcc -> DIS, RB: DIS -> THR, C: THR -> GND
        d.add(elm.Resistor().at((-3.4, vcc_y)).to((-3.4, a["DIS"].y))
              .label(f"RA {_r(p['ra'])}"))
        line((-3.4, a["DIS"].y), a["DIS"])
        dot((-3.4, a["DIS"].y))
        d.add(elm.Resistor().at((-3.4, a["DIS"].y)).to((-3.4, a["THR"].y))
              .label(f"RB {_r(p['rb'])}"))
        line((-3.4, a["THR"].y), a["THR"])
        dot((-3.4, a["THR"].y))
        line(a["TRG"], (-3.4, a["TRG"].y))
        line((-3.4, a["TRG"].y), (-3.4, a["THR"].y))
        d.add(elm.Capacitor().at((-3.4, a["THR"].y)).to((-3.4, gnd_y))
              .label(f"C {_c(p['c'])}"))
        line((-3.4, gnd_y), (a["GND"].x, gnd_y))
        line(a["GND"], (a["GND"].x, gnd_y))
        ground((a["GND"].x, gnd_y))
        # output + control cap
        line(a["OUT"], (a["OUT"].x + 2.2, a["OUT"].y))
        dot((a["OUT"].x + 2.2, a["OUT"].y), "out")
        d.add(elm.Capacitor().at(a["CTL"]).to((a["CTL"].x, gnd_y))
              .label("10nF"))
        line((a["CTL"].x, gnd_y), (a["GND"].x, gnd_y))

    else:
        raise ValueError(f"no schematic for {class_name!r}")
    return d.get_imagedata("svg")
