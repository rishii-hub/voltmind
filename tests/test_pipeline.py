import json
from dataclasses import dataclass

from voltmind.pipeline import apply_patch, canonical, parse_json_reply, solve
from voltmind.sanitizer import SecurityHalt, Violation


@dataclass
class FakeSim:
    returncode: int = 0
    stdout: str = "v(out) = 5.000000e+00\n"
    stderr: str = ""


def fake_runner(deck, timeout_s=30.0):
    import re
    vin = float(re.search(r"V1 in 0 DC ([\d.]+)", deck).group(1))
    r1 = float(re.search(r"R1 in out ([\d.]+)", deck).group(1))
    r2 = float(re.search(r"R2 out 0 ([\d.]+)", deck).group(1))
    return FakeSim(stdout=f"v(out) = {vin * r2 / (r1 + r2):.6e}\n")


def scripted_llm(replies):
    it = iter(replies)
    return lambda prompt: next(it)


def test_parse_json_reply_with_fences_and_prose():
    assert parse_json_reply('Here:\n```json\n{"a": {"b": 1}}\n```') == \
        {"a": {"b": 1}}


def test_apply_patch_dotted():
    spec = {"class": "rc_lpf", "params": {"r": "1kohm"}}
    out = apply_patch(spec, {"params.r": "10kohm"})
    assert out["params"]["r"] == "10kohm"
    assert spec["params"]["r"] == "1kohm"  # original untouched


def test_pass_at_1():
    llm = scripted_llm([json.dumps(
        {"class": "voltage_divider",
         "params": {"vin": "10V", "r1": "10kohm", "r2": "10kohm"}})])
    result = solve("divider 10V 10k 10k", llm, target=5.0,
                   runner=fake_runner)
    assert result.passed and result.pass_at_1
    assert result.measured == 5.0


def test_repair_via_patch_after_spec_failure():
    # First spec targets 2.5V (measured fake 5V fails), patch r2 up.
    replies = [
        json.dumps({"class": "voltage_divider",
                    "params": {"vin": 10, "r1": "30kohm", "r2": "10kohm"}}),
        json.dumps({"patch": {"params.r1": "10kohm"}}),
    ]
    result = solve("divider giving 5V", scripted_llm(replies),
                   target=5.0, runner=fake_runner)
    assert result.passed and not result.pass_at_1
    assert [a.stage for a in result.attempts] == ["spec", "ok"]


def test_noop_patch_aborts():
    replies = [
        json.dumps({"class": "voltage_divider",
                    "params": {"vin": 10, "r1": "30kohm", "r2": "10kohm"}}),
        json.dumps({"patch": {"params.r1": "30kohm"}}),
    ]
    result = solve("divider", scripted_llm(replies), target=5.0,
                   runner=fake_runner)
    assert not result.passed
    assert result.attempts[-1].stage == "noop"
    assert len(result.attempts) == 2


def test_lint_failure_then_patch():
    replies = [
        json.dumps({"class": "rc_lpf", "params": {"resistance": 1000}}),
        json.dumps({"patch": {"params": {"r": "10kohm", "c": "100nF"}}}),
    ]

    def runner(deck, timeout_s=30.0):
        # AC table with fc at 159Hz
        return FakeSim(stdout=(
            "0 1.0e+00 1.0e+00 0\n"
            "1 1.5915e+02 7.071e-01 -45\n"
            "2 1.0e+04 1.59e-02 -89\n"))

    result = solve("rc lpf", scripted_llm(replies), target=159.15,
                   runner=runner)
    assert result.passed
    assert [a.stage for a in result.attempts] == ["lint", "ok"]


def test_security_halt_never_retried():
    calls = {"llm": 0}

    def llm(prompt):
        calls["llm"] += 1
        return json.dumps({"class": "voltage_divider", "params": {}})

    def runner(deck, timeout_s=30.0):
        raise SecurityHalt([Violation("shell", 1, "shell")])

    result = solve("x", llm, target=5.0, runner=runner)
    assert not result.passed
    assert result.attempts[-1].stage == "security"
    assert calls["llm"] == 1


def test_max_attempts_and_parse_failures():
    llm = scripted_llm(["no json here"] * 4)
    result = solve("x", llm, runner=fake_runner)
    assert not result.passed
    assert len(result.attempts) == 4
    assert all(a.stage == "parse" for a in result.attempts)


def test_canonical_ignores_key_order():
    assert canonical({"b": 1, "a": 2}) == canonical({"a": 2, "b": 1})
