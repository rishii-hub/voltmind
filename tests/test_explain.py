from voltmind.designer import design
from voltmind.explain import explain
from voltmind.templates import TEMPLATES

TARGETS = {"voltage_divider": 3, "rc_lpf": 1000, "rc_hpf": 500,
           "inverting_opamp": 20, "noninverting_opamp": 5,
           "opamp_integrator": 2, "ce_bjt": 10,
           "half_wave_rectifier": 14.3, "full_wave_rectifier": 12.6,
           "zener_regulator": 9.1, "astable_555": 1000,
           "sallen_key_lpf": 1000, "summing_opamp": 2,
           "opamp_differentiator": 1, "schmitt_trigger": 2,
           "emitter_follower": 0.95}


def test_every_class_explains_with_formula():
    for cls in TEMPLATES:
        steps = explain(cls, TARGETS[cls],
                        design(cls, TARGETS[cls],
                               {"vin": 15, "vm": 15}))
        assert len(steps) >= 3, cls
        assert "Target" in steps[0], cls
