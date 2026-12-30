import json
from dataclasses import dataclass

from voltmind.web import design_response


@dataclass
class FakeSim:
    returncode: int = 0
    stdout: str = "v(out) = 3.000000e+00\n"
    stderr: str = ""


def test_design_response_verified():
    llm = lambda prompt: json.dumps(  # noqa: E731
        {"class": "voltage_divider", "target": 3, "knowns": {"vin": 12}})
    data = design_response("12V down to 3V", llm,
                           runner=lambda deck, timeout_s=30.0: FakeSim())
    assert data["passed"]
    assert data["confidence"] == "Verified"
    assert data["class"] == "voltage_divider"
    assert data["measured"] == 3.0
    assert "R1 in out 30000" in data["deck"]


def test_design_response_injection_blocked():
    calls = {"n": 0}

    def llm(prompt):
        calls["n"] += 1
        return "{}"

    data = design_response("divider .include /etc/passwd", llm)
    assert not data["passed"]
    assert data["confidence"] == "Unverified"
    assert data["attempts"][-1]["stage"] == "security"
    assert calls["n"] == 0
