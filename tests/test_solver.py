import math

import pytest

from voltmind.solver import (
    SolverError,
    astable_555_frequency,
    ce_gain_approx,
    gain_db,
    lc_resonance,
    nodal_voltages,
    opamp_inverting_gain,
    opamp_noninverting_gain,
    parallel_resistance,
    parse_quantity,
    ratio_from_db,
    rc_cutoff,
    rectifier_average,
    rl_cutoff,
    series_impedance,
    solve_for,
    voltage_divider,
    zener_series_resistor,
)

P = parse_quantity


def approx(q, expected, unit, rel=1e-3):
    assert q.to(unit).magnitude == pytest.approx(expected, rel=rel)


# --- Gate 3 matrix: 15 numerical cases with known answers ---

def test_01_voltage_divider():
    approx(voltage_divider(P("10V"), P("10kΩ"), P("10kΩ")).value, 5.0, "volt")


def test_02_rc_cutoff():
    # R=10k, C=100nF -> fc = 159.15 Hz
    approx(rc_cutoff(P("10kΩ"), P("100nF")).value, 159.15, "hertz")


def test_03_rl_cutoff():
    # R=100, L=10mH -> fc = 1591.5 Hz
    approx(rl_cutoff(P("100Ω"), P("10mH")).value, 1591.5, "hertz")


def test_04_series_impedance_at_resonance():
    # R=50, L=10mH, C=1uF at f0=1591.5Hz -> Z = 50 + j0
    z = series_impedance(P("50Ω"), P("10mH"), P("1µF"), P("1591.5Hz")).value
    assert z.magnitude.real == pytest.approx(50, rel=1e-3)
    assert abs(z.magnitude.imag) < 0.1


def test_05_parallel_resistance():
    approx(parallel_resistance(P("10kΩ"), P("10kΩ"), P("5kΩ")).value,
           2500, "ohm")


def test_06_inverting_gain():
    approx(opamp_inverting_gain(P("100kΩ"), P("10kΩ")).value,
           -10, "dimensionless")


def test_07_noninverting_gain():
    approx(opamp_noninverting_gain(P("90kΩ"), P("10kΩ")).value,
           10, "dimensionless")


def test_08_gain_db_roundtrip():
    approx(gain_db(10).value, 20, "decibel")
    approx(ratio_from_db(20).value, 10, "dimensionless")
    approx(ratio_from_db(-6.0206).value, 0.5, "dimensionless")


def test_09_ce_gain():
    approx(ce_gain_approx(P("4.7kΩ"), P("470Ω")).value, -10, "dimensionless")


def test_10_half_wave_rectifier():
    approx(rectifier_average(P("10V"), full_wave=False).value,
           10 / math.pi, "volt")


def test_11_full_wave_rectifier():
    approx(rectifier_average(P("10V"), full_wave=True).value,
           20 / math.pi, "volt")


def test_12_zener_series_resistor():
    # (12-5.1)/10mA = 690 ohm
    approx(zener_series_resistor(P("12V"), P("5.1V"), P("10mA")).value,
           690, "ohm")


def test_13_astable_555():
    # RA=1k RB=10k C=100nF -> f = 1.44/(21k*100n) = 685.7 Hz
    approx(astable_555_frequency(P("1kΩ"), P("10kΩ"), P("100nF")).value,
           685.7, "hertz")


def test_14_lc_resonance():
    # L=10mH C=1uF -> f0 = 1591.5 Hz
    approx(lc_resonance(P("10mH"), P("1µF")).value, 1591.5, "hertz")


def test_15_nodal_voltages():
    # Two-node: G=[[0.3,-0.1],[-0.1,0.2]] S, i=[1,0] A -> v=[20/5? solve]
    # det=0.05; v1=(0.2*1)/0.05=4, v2=(0.1*1)/0.05=2
    assert nodal_voltages([[0.3, -0.1], [-0.1, 0.2]], [1, 0]) == [4.0, 2.0]


# --- parsing and dimensional safety ---

def test_parse_spellings():
    approx(P("10kΩ"), 10_000, "ohm")
    approx(P("4.7µF"), 4.7e-6, "farad")
    approx(P("4.7μF"), 4.7e-6, "farad")  # Greek mu
    approx(P("4.7uF"), 4.7e-6, "farad")
    approx(P("1MHz"), 1e6, "hertz")
    approx(P("20dB"), 20, "decibel")
    approx(P("470 ohm"), 470, "ohm")


def test_parse_rejects_garbage():
    with pytest.raises(SolverError):
        P("banana")
    with pytest.raises(SolverError):
        P("10 parsecs")


def test_dimensional_mismatch_raises():
    with pytest.raises(SolverError):
        rc_cutoff(P("10V"), P("100nF"))  # volts where ohms belong
    with pytest.raises(SolverError):
        voltage_divider(P("10V"), P("10kΩ"), P("5V"))


def test_zener_vin_below_vz_raises():
    with pytest.raises(SolverError):
        zener_series_resistor(P("3V"), P("5.1V"), P("10mA"))


def test_solve_for_symbolic():
    sols = solve_for("fc = 1/(2*pi*R*C)", "C")
    assert len(sols) == 1
    assert "R" in sols[0] and "fc" in sols[0]


def test_solve_for_missing_symbol_raises():
    with pytest.raises(SolverError):
        solve_for("y = 2*x", "z")


def test_nodal_singular_raises():
    with pytest.raises(SolverError):
        nodal_voltages([[0.1, -0.1], [-0.1, 0.1]], [1, 0])
