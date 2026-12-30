import json
from dataclasses import dataclass

import pytest

from voltmind.designer import DesignError, design
from voltmind.pipeline import solve_design
from voltmind.templates import TEMPLATES, build_netlist

CASES = [
    ("voltage_divider", 3.0, {"vin": 12}),
    ("rc_lpf", 1000.0, {}),
    ("rc_hpf", 500.0, {}),
    ("inverting_opamp", 20.0, {}),
    ("noninverting_opamp", 5.0, {}),
    ("opamp_integrator", 2.0, {}),
    ("ce_bjt", 10.0, {"vcc": 12}),
    ("half_wave_rectifier", 14.3, {"vm": 15}),
    ("full_wave_rectifier", 12.6, {"vm": 14}),
    ("zener_regulator", 9.1, {"vin": 15}),
    ("astable_555", 1000.0, {"vcc": 5}),
    ("sallen_key_lpf", 1000.0, {}),
    ("summing_opamp", 2.0, {}),
    ("opamp_differentiator", 1.0, {}),
    ("schmitt_trigger", 2.0, {"vsat": 10}),
    ("emitter_follower", 0.95, {"vcc": 12}),
]


@pytest.mark.parametrize("cls,target,knowns", CASES)
def test_design_hits_target_in_theory(cls, target, knowns):
    params = design(cls, target, knowns)
    _, params = build_netlist(cls, params)
    assert TEMPLATES[cls].expected(params) == pytest.approx(target, rel=1e-6)


def test_design_rejects_impossible():
    with pytest.raises(DesignError):
        design("voltage_divider", 15.0, {"vin": 12})
    with pytest.raises(DesignError):
        design("noninverting_opamp", 0.5)
    with pytest.raises(DesignError):
        design("buck", 5.0)


@dataclass
class FakeSim:
    returncode: int = 0
    stdout: str = "v(out) = 3.000000e+00\n"
    stderr: str = ""


def test_solve_design_end_to_end():
    llm = lambda prompt: json.dumps(  # noqa: E731
        {"class": "voltage_divider", "target": 3, "knowns": {"vin": 12}})
    result = solve_design("12V down to 3V", llm, target=3.0,
                          runner=lambda deck, timeout_s=30.0: FakeSim())
    assert result.passed and result.pass_at_1
    assert result.final_spec["params"]["r1"] == pytest.approx(30e3)


def test_solve_design_ratio_correction():
    # Sim measures 10% high first, then exact: correction must converge.
    outputs = iter(["v(out) = 3.300000e+00\n", "v(out) = 3.000000e+00\n"])
    llm = lambda prompt: json.dumps(  # noqa: E731
        {"class": "voltage_divider", "target": 3, "knowns": {"vin": 12}})
    result = solve_design(
        "12V down to 3V", llm, target=3.0, tolerance=0.05,
        runner=lambda deck, timeout_s=30.0: FakeSim(stdout=next(outputs)))
    assert result.passed
    assert [a.stage for a in result.attempts] == ["spec", "ok"]


def test_solve_design_refuses_targetless_question():
    from voltmind.pipeline import solve_design
    calls = []
    result = solve_design(
        "How does a zener diode regulate voltage?",
        lambda prompt: calls.append(prompt) or "{}")
    assert not result.passed
    assert result.attempts[0].stage == "parse"
    assert calls == []  # model never gets to invent a target


def test_missing_ngspice_is_reported_not_crash():
    from voltmind.pipeline import solve_design

    def runner(deck, timeout_s=30.0):
        raise RuntimeError("ngspice not found")

    result = solve_design(
        "Design an RC low-pass filter with cutoff 1kHz",
        lambda prompt: '{"class": "rc_lpf", "target": 1000}',
        runner=runner)
    assert not result.passed
    assert result.attempts[-1].stage == "sim"
    assert "ngspice not found" in result.attempts[-1].detail
