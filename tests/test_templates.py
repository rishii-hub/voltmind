import math

import pytest

from voltmind import sim_output
from voltmind.lint_ir import lint_ir
from voltmind.sanitizer import scan
from voltmind.templates import TEMPLATES, TemplateError, build_netlist

EXPECTED_CLASSES = {
    "voltage_divider", "rc_lpf", "rc_hpf", "inverting_opamp",
    "noninverting_opamp", "opamp_integrator", "ce_bjt",
    "half_wave_rectifier", "full_wave_rectifier", "zener_regulator",
    "astable_555", "sallen_key_lpf", "summing_opamp", "opamp_differentiator",
    "schmitt_trigger", "emitter_follower",
}


def test_all_16_classes_present():
    assert set(TEMPLATES) == EXPECTED_CLASSES


@pytest.mark.parametrize("name", sorted(EXPECTED_CLASSES))
def test_default_deck_clean(name):
    deck, _ = build_netlist(name)
    assert scan(deck) == []
    assert lint_ir(deck) == []
    assert ".print" in deck or "print v(" in deck  # batch output directive


def test_params_accept_unit_strings():
    deck, params = build_netlist("rc_lpf", {"r": "10kΩ", "c": "100nF"})
    assert params["r"] == pytest.approx(10_000)
    assert params["c"] == pytest.approx(100e-9)
    assert "10000" in deck


def test_unknown_param_rejected():
    with pytest.raises(TemplateError):
        build_netlist("rc_lpf", {"resistance": 1000})


def test_out_of_range_rejected():
    with pytest.raises(TemplateError):
        build_netlist("rc_lpf", {"r": 0.001})
    with pytest.raises(TemplateError):
        build_netlist("voltage_divider", {"vin": 500})


def test_wrong_unit_rejected():
    with pytest.raises(TemplateError):
        build_netlist("rc_lpf", {"r": "10V"})


def test_unknown_class_rejected():
    with pytest.raises(TemplateError):
        build_netlist("buck_converter")


def test_expected_metrics():
    assert TEMPLATES["rc_lpf"].expected({"r": 10e3, "c": 100e-9}) == \
        pytest.approx(159.15, rel=1e-3)
    assert TEMPLATES["astable_555"].expected(
        {"vcc": 5, "ra": 1e3, "rb": 10e3, "c": 100e-9}) == \
        pytest.approx(685.7, rel=1e-3)


# --- sim_output parsers on synthetic ngspice-style output ---

AC_TABLE = """
Index   frequency       vm(out)         vp(out)
--------------------------------------------------------------------------------
0       1.000000e+00    1.000000e+00    -3.600000e-01
1       1.000000e+01    9.980000e-01    -3.600000e+00
2       1.000000e+02    8.460000e-01    -3.210000e+01
3       1.591500e+02    7.071000e-01    -4.500000e+01
4       1.000000e+03    1.570000e-01    -8.100000e+01
"""


def test_parse_table_and_cutoff():
    rows = sim_output.parse_table(AC_TABLE)
    assert len(rows) == 5
    assert sim_output.cutoff_frequency(rows) == pytest.approx(159.15, rel=0.02)
    assert sim_output.value_at_x(rows, 10) == pytest.approx(0.998, rel=1e-3)


def test_parse_scalar():
    assert sim_output.parse_scalar("v(out) = 2.500000e+00\n", "v(out)") == 2.5


def test_oscillation_frequency():
    rows = [[t / 1000, 2.5 + 2.5 * math.sin(2 * math.pi * 100 * t / 1000)]
            for t in range(0, 100)]
    assert sim_output.oscillation_frequency(rows) == pytest.approx(100, rel=0.02)


def test_average_after():
    rows = [[0.0, 0.0], [0.05, 10.0], [0.09, 8.0], [0.1, 8.0]]
    assert sim_output.average_after(rows, 0.08) == pytest.approx(8.0)


def test_sallen_key_is_unity_follower_not_open_loop():
    deck, _ = build_netlist("sallen_key_lpf")
    assert "E1 out 0 vp out 100000" in deck
