"""Deterministic inverse design: spec target -> component values.

Gate 6 v1 proved the 3B model cannot do design arithmetic (pass@4
1/11 on spec-only prompts; it anchored on catalog defaults and
oscillated in repair). Per the core thesis, arithmetic moves into
code: the LLM extracts {class, target, knowns}, this module computes
params from the same formulas the templates verify against.
"""

from __future__ import annotations

import math


class DesignError(ValueError):
    pass


def _known(knowns: dict, key: str, default: float) -> float:
    value = knowns.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def design(class_name: str, target: float,
           knowns: dict | None = None) -> dict[str, float]:
    """Params hitting `target` (the template's spec metric)."""
    k = knowns or {}
    if target <= 0:
        raise DesignError(f"target must be positive, got {target}")
    if class_name == "voltage_divider":
        vin = _known(k, "vin", 12.0)
        if target >= vin:
            raise DesignError("divider target must be below vin")
        r2 = 10e3
        return {"vin": vin, "r1": r2 * (vin / target - 1), "r2": r2}
    if class_name in ("rc_lpf", "rc_hpf"):
        c = 100e-9
        return {"r": 1 / (2 * math.pi * target * c), "c": c}
    if class_name == "inverting_opamp":
        return {"rin": 10e3, "rf": target * 10e3}
    if class_name == "noninverting_opamp":
        if target < 1:
            raise DesignError("non-inverting gain must be >= 1")
        return {"r1": 10e3, "rf": (target - 1) * 10e3}
    if class_name == "opamp_integrator":
        c = 100e-9
        return {"r": 1 / (2 * math.pi * 159.15 * target * c), "c": c}
    if class_name == "ce_bjt":
        vcc = _known(k, "vcc", 12.0)
        re_ = 470.0
        x = target * (re_ + 10)  # required Rc || 10k load
        if x >= 10e3:
            raise DesignError(f"CE gain {target} unreachable with Re=470")
        return {"vcc": vcc, "rc": x * 10e3 / (10e3 - x), "re": re_}
    if class_name == "half_wave_rectifier":
        vm = _known(k, "vm", target + 0.7)
        return {"vm": vm, "freq": _known(k, "freq", 50.0),
                "rl": 10e3, "c": 100e-6}
    if class_name == "full_wave_rectifier":
        vm = _known(k, "vm", target + 1.4)
        return {"vm": vm, "freq": _known(k, "freq", 50.0),
                "rl": 10e3, "c": 100e-6}
    if class_name == "zener_regulator":
        vin = _known(k, "vin", target + 6.0)
        if vin <= target:
            raise DesignError("zener vin must exceed vz")
        # ~10mA through Rs at the design point
        return {"vin": vin, "vz": target,
                "rs": (vin - target) / 0.010, "rl": 10e3}
    if class_name == "astable_555":
        c = 100e-9
        ra = 1e3
        rb = (1.44 / (target * c) - ra) / 2
        if rb <= 0:
            raise DesignError(f"555 frequency {target} too high for C=100nF")
        return {"vcc": _known(k, "vcc", 5.0), "ra": ra, "rb": rb, "c": c}
    if class_name == "sallen_key_lpf":
        c = 100e-9
        return {"r": 1 / (2 * math.pi * target * c * math.sqrt(2)),
                "c": c}
    if class_name == "summing_opamp":
        return {"rin": 10e3, "rf": target * 10e3}
    if class_name == "opamp_differentiator":
        c = 100e-9
        return {"r": target / (2 * math.pi * 159.15 * c), "c": c}
    if class_name == "schmitt_trigger":
        vsat = _known(k, "vsat", 10.0)
        if target >= 2 * vsat:
            raise DesignError("hysteresis must be below 2*vsat")
        r2 = 100e3
        return {"vsat": vsat, "r1": target / (2 * vsat) * r2, "r2": r2}
    if class_name == "emitter_follower":
        if target >= 1:
            raise DesignError("emitter follower gain must be below 1")
        x = 25 * target / (1 - target)  # required Re || 10k
        if x >= 10e3:
            raise DesignError(f"gain {target} unreachable into 10k load")
        return {"vcc": _known(k, "vcc", 12.0),
                "re": x * 10e3 / (10e3 - x)}
    raise DesignError(f"unknown circuit class {class_name!r}")
