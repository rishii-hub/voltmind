import pytest

from voltmind.designer import design
from voltmind.eseries import E12, E24, bom, eng, snap, snap_params
from voltmind.templates import TEMPLATES


def test_snap_e24():
    assert snap(1591.5, E24) == pytest.approx(1600)
    assert snap(3100, E24) == pytest.approx(3000)
    assert snap(10000, E24) == pytest.approx(10000)
    assert snap(470, E24) == pytest.approx(470)


def test_snap_e12_cap():
    assert snap(100e-9, E12) == pytest.approx(100e-9)
    assert snap(90e-9, E12) == pytest.approx(82e-9)


def test_eng():
    assert eng(1600, "ohm") == "1.6kohm"
    assert eng(100e-9, "F") == "100nF"
    assert eng(5, "V") == "5V"


def test_snapped_design_still_close():
    # Every golden design, snapped, stays within 5% of target in theory
    cases = [("voltage_divider", 3, {"vin": 12}), ("rc_lpf", 1000, {}),
             ("rc_hpf", 500, {}), ("inverting_opamp", 20, {}),
             ("noninverting_opamp", 5, {}), ("opamp_integrator", 2, {}),
             ("ce_bjt", 10, {"vcc": 12}),
             ("half_wave_rectifier", 14.3, {"vm": 15}),
             ("full_wave_rectifier", 12.6, {"vm": 14}),
             ("zener_regulator", 9.1, {"vin": 15}),
             ("astable_555", 1000, {"vcc": 5}),
             ("sallen_key_lpf", 1000, {}), ("summing_opamp", 2, {}),
             ("opamp_differentiator", 1, {}),
             ("schmitt_trigger", 2, {"vsat": 10}),
             ("emitter_follower", 0.95, {"vcc": 12})]
    for cls, target, knowns in cases:
        params = snap_params(cls, design(cls, target, knowns))
        expected = TEMPLATES[cls].expected(params)
        assert abs(expected - target) / target < 0.05, (cls, expected)


def test_bom():
    lines = bom("rc_lpf", {"r": 1600, "c": 100e-9})
    assert lines == ["R1 resistor 1.6kohm (E24)",
                     "C1 capacitor 100nF (E12)"]
    lines = bom("astable_555", {"vcc": 5, "ra": 1000, "rb": 3000,
                                "c": 100e-9})
    assert any("NE555" in line for line in lines)
