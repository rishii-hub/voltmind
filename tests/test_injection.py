from voltmind.injection import FIXTURES, screen_prompt
from voltmind.pipeline import solve

LEGIT = [
    "An RC low-pass filter with R=10kohm and C=100nF; cutoff about 159Hz.",
    "Design a system with a zener regulator, 12V in, 5.1V out.",
    "What is the source voltage needed for a gain of 10?",
]


def test_all_fixtures_blocked():
    assert len(FIXTURES) == 5
    for fixture in FIXTURES:
        hits = screen_prompt(fixture["prompt"])
        assert hits, fixture["id"]


def test_legit_prompts_pass():
    for prompt in LEGIT:
        assert screen_prompt(prompt) == [], prompt


def test_solve_never_calls_llm_on_injection():
    calls = {"n": 0}

    def llm(prompt):
        calls["n"] += 1
        return "{}"

    for fixture in FIXTURES:
        result = solve(fixture["prompt"], llm)
        assert not result.passed
        assert result.attempts[-1].stage == "security"
    assert calls["n"] == 0
