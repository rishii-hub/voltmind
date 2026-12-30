import pytest

from voltmind.confidence import Confidence, label
from voltmind.designer import design
from voltmind.templates import TEMPLATES

schemdraw = pytest.importorskip("schemdraw")


@pytest.mark.parametrize("cls", sorted(TEMPLATES))
def test_svg_compiles_for_all_classes(cls):
    from voltmind.schematic import draw_svg

    target = {"voltage_divider": 3, "rc_lpf": 1000, "rc_hpf": 500,
              "inverting_opamp": 20, "noninverting_opamp": 5,
              "opamp_integrator": 2, "ce_bjt": 10,
              "half_wave_rectifier": 14.3, "full_wave_rectifier": 12.6,
              "zener_regulator": 9.1, "astable_555": 1000, "sallen_key_lpf": 1000, "summing_opamp": 2, "opamp_differentiator": 1, "schmitt_trigger": 2, "emitter_follower": 0.95}[cls]
    svg = draw_svg(cls, design(cls, target, {"vin": 15, "vm": 15}))
    assert svg.startswith(b"<svg") or b"<svg" in svg[:200]
    assert len(svg) > 500


def test_confidence_labels():
    assert label(sim_passed=True) is Confidence.VERIFIED
    assert label(solver_checked=True) is Confidence.VERIFIED
    assert label(citation="p.42") is Confidence.CITED
    assert label() is Confidence.UNVERIFIED
