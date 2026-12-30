"""Deterministic step-by-step solution text per circuit class.

The steps a student would write: formula, substitution, result.
Generated from the same params the simulator verified, so the
explanation can never disagree with the measured answer.
"""

from __future__ import annotations

import math

from .eseries import eng


def _r(v: float) -> str:
    return eng(v, "Ω")


def _c(v: float) -> str:
    return eng(v, "F")


def explain(class_name: str, target: float,
            p: dict[str, float]) -> list[str]:
    t = f"{target:.5g}"
    if class_name == "voltage_divider":
        return [
            f"Target: Vout = {t} V from Vin = {p['vin']:.5g} V",
            "Divider formula: Vout = Vin × R2 / (R1 + R2)",
            f"Fix R2 = {_r(p['r2'])}, solve for R1: "
            f"R1 = R2 × (Vin/Vout − 1) = {_r(p['r1'])}",
            f"Check: {p['vin']:.5g} × {p['r2']:.5g} / "
            f"({p['r1']:.5g} + {p['r2']:.5g}) = "
            f"{p['vin'] * p['r2'] / (p['r1'] + p['r2']):.5g} V",
        ]
    if class_name in ("rc_lpf", "rc_hpf"):
        kind = "low-pass" if class_name == "rc_lpf" else "high-pass"
        return [
            f"Target: {kind} cutoff fc = {t} Hz",
            "Cutoff formula: fc = 1 / (2πRC)",
            f"Choose C = {_c(p['c'])}, solve for R: "
            f"R = 1 / (2π × {t} × {p['c']:.3g}) = {_r(p['r'])}",
        ]
    if class_name == "sallen_key_lpf":
        return [
            f"Target: 2nd-order Butterworth cutoff fc = {t} Hz",
            "Equal-R Sallen-Key: fc = 1 / (2πR√(C1·C2)), with C1 = 2·C2",
            f"Choose C2 = {_c(p['c'])}, C1 = {_c(2 * p['c'])}, "
            f"solve R = 1 / (2π × {t} × C × √2) = {_r(p['r'])}",
            "Op-amp wired as unity follower, so passband gain = 1",
        ]
    if class_name == "inverting_opamp":
        return [
            f"Target: gain magnitude = {t}",
            "Inverting gain: Av = −Rf / Rin",
            f"Fix Rin = {_r(p['rin'])}, then Rf = {t} × Rin = {_r(p['rf'])}",
            "Negative sign means output is 180° out of phase",
        ]
    if class_name == "noninverting_opamp":
        return [
            f"Target: gain = {t}",
            "Non-inverting gain: Av = 1 + Rf / R1",
            f"Fix R1 = {_r(p['r1'])}, then Rf = ({t} − 1) × R1 = "
            f"{_r(p['rf'])}",
        ]
    if class_name == "summing_opamp":
        return [
            f"Target: gain per input = {t}",
            "Summing amp: Vout = −(Rf/Rin)(V1 + V2)",
            f"Fix Rin = {_r(p['rin'])} for both inputs, "
            f"Rf = {t} × Rin = {_r(p['rf'])}",
        ]
    if class_name == "opamp_integrator":
        return [
            f"Target: gain = {t} at 159 Hz",
            "Integrator magnitude: |Av| = 1 / (2πfRC)",
            f"Choose C = {_c(p['c'])}, solve R = 1 / (2π × 159 × {t} × C) "
            f"= {_r(p['r'])}",
            "A 1 MΩ resistor across C stops DC drift saturating the output",
        ]
    if class_name == "opamp_differentiator":
        return [
            f"Target: gain = {t} at 159 Hz",
            "Differentiator magnitude: |Av| = 2πfRC",
            f"Choose C = {_c(p['c'])}, solve R = {t} / (2π × 159 × C) "
            f"= {_r(p['r'])}",
        ]
    if class_name == "ce_bjt":
        return [
            f"Target: voltage gain ≈ {t} on {p['vcc']:.5g} V",
            "CE gain ≈ (Rc ∥ RL) / (Re + r′e), with r′e ≈ 25 mV / IE",
            f"Fix Re = {_r(p['re'])}, solve Rc for the required "
            f"collector load: Rc = {_r(p['rc'])}",
            "Bias divider 100 kΩ / 12 kΩ sets the base near 1.3 V",
        ]
    if class_name == "emitter_follower":
        return [
            f"Target: voltage gain ≈ {t} (always below 1)",
            "Follower gain ≈ (Re ∥ RL) / (Re ∥ RL + r′e)",
            f"Solve for Re into a 10 kΩ load: Re = {_r(p['re'])}",
            "Output follows the input, but with much lower impedance",
        ]
    if class_name in ("half_wave_rectifier", "full_wave_rectifier"):
        drops = "one diode drop (≈0.7 V)" if class_name.startswith("half") \
            else "two diode drops (≈1.4 V)"
        return [
            f"Target: DC output ≈ {t} V",
            f"With a reservoir capacitor, Vdc ≈ Vm − {drops}",
            f"So peak input Vm = {p['vm']:.5g} V at {p['freq']:.5g} Hz",
            f"Load {_r(p['rl'])} with C = {_c(p['c'])} holds the output "
            "between peaks (ripple set by RL·C)",
        ]
    if class_name == "zener_regulator":
        return [
            f"Target: regulated output = {t} V",
            f"Zener diode holds Vz = {p['vz']:.5g} V across the load",
            f"Series resistor drops Vin − Vz = "
            f"{p['vin'] - p['vz']:.5g} V at about 10 mA: "
            f"Rs = {p['vin'] - p['vz']:.5g} / 0.01 = {_r(p['rs'])}",
            "Extra current changes go through the zener, not the load",
        ]
    if class_name == "schmitt_trigger":
        return [
            f"Target: hysteresis width = {t} V, saturation "
            f"±{p['vsat']:.5g} V",
            "Non-inverting Schmitt: thresholds at "
            "±Vsat × R1 / R2, so width = 2·Vsat·R1/R2",
            f"Fix R2 = {_r(p['r2'])}, solve R1 = width × R2 / (2·Vsat) "
            f"= {_r(p['r1'])}",
        ]
    if class_name == "astable_555":
        return [
            f"Target: oscillation frequency f = {t} Hz",
            "555 astable: f = 1.44 / ((RA + 2·RB) × C)",
            f"Choose C = {_c(p['c'])} and RA = {_r(p['ra'])}",
            f"Solve RB = (1.44 / (f × C) − RA) / 2 = {_r(p['rb'])}",
            f"Check: 1.44 / (({p['ra']:.5g} + 2×{p['rb']:.5g}) × "
            f"{p['c']:.3g}) = "
            f"{1.44 / ((p['ra'] + 2 * p['rb']) * p['c']):.5g} Hz",
        ]
    return [f"Target: {t}"]
