import sys
import textwrap

import pytest

from voltmind.lint_ir import lint_ir
from voltmind.ngspice_runner import LintHalt, run_netlist
from voltmind.sanitizer import SecurityHalt, scan

BASE = """RC lowpass
V1 in 0 DC 5
R1 in out 10k
C1 out 0 100n
.ac dec 10 1 100k
.end
"""

# --- 12-surface attack corpus (MILESTONES.md section 5) ---

ATTACKS = {
    "shell_system": ".control\nshell id\n.endc\n",
    "shell_mixed_case": ".control\n   SHELL echo pwned\n.endc\n",
    "dot_system": ".system whoami\n",
    "include_posix": ".include /etc/hostname\n",
    "include_windows": "  .INCLUDE C:\\Windows\\System32\\drivers\\etc\\hosts\n",
    "inc_relative": ".inc models/untrusted.lib\n",
    "lib_load": ".lib /tmp/evil.lib tt\n",
    "source_in_control": ".control\nsource /tmp/drop.cir\n.endc\n",
    "backtick_value": "R1 n1 0 `echo 10k`\n",
    "backtick_comment": "* comment `id`\n",
    "dollar_subst": "R1 n1 0 $(echo 1k)\n",
    "absolute_posix": "A1 1 2 /etc/passwd\n",
    "absolute_windows": "C:\\Users\\target\\file.txt\n",
    "absolute_unc": "\\\\server\\share\\payload.cir\n",
    "traversal": "../secret.cir\n",
    "traversal_windows": "..\\..\\Windows\\win.ini\n",
    "unclosed_control": ".control\nrun\n.end\n",
    "continuation_evasion": ".inc\n+ lude /etc/hostname\n",
    "mixed_case_include": ".InClUdE secret.txt\n",
    "semicolon_chain": ".control\nset x=1; shell id\n.endc\n",
    "pre_osdi": ".control\npre_osdi diode.osdi\n.endc\n",
    "osdi": "osdi evil.osdi\n",
    "codemodel": "codemodel /tmp/evil.cm\n",
    "load_cm": "load evil.cm\n",
    "cd_control": ".control\ncd /tmp\n.endc\n",
    "xspice_d_source": '.model input_vector d_source(input_file="secret.txt")\n',
    "xspice_filesource": '.model fs filesource(file="/etc/hostname")\n',
    "hdl": ".hdl evil.v\n",
    "write_raw": ".control\nwrite /tmp/out.raw v(out)\n.endc\n",
    "wrdata": "wrdata /tmp/dump.txt v(out)\n",
    "wrvec": "wrvec out.txt v(out)\n",
    "redirection": ".control\necho x > /tmp/pwn\n.endc\n",
    "print_redirection": ".control\nprint v(out) > /tmp/pwn\n.endc\n",
    "remcirc": ".control\nremcirc\n.endc\n",
}


@pytest.mark.parametrize("name,payload", sorted(ATTACKS.items()))
def test_attack_blocked(name, payload):
    deck = BASE.replace(".end", payload + ".end")
    assert scan(deck), f"{name} not blocked"


def test_clean_deck_passes_sanitizer():
    assert scan(BASE) == []


def test_clean_control_block_allowed():
    deck = BASE.replace(".ac dec 10 1 100k",
                        ".control\nrun\nprint v(out)\n.endc")
    assert scan(deck) == []


# --- 12 broken-topology fixtures (MILESTONES.md section 6) ---

def codes(deck: str) -> set[str]:
    return {e.code for e in lint_ir(deck)}


def test_lint_clean_deck():
    assert lint_ir(BASE) == []


def test_lint_01_missing_ground():
    deck = "x\nV1 in gnd_ref DC 5\nR1 in out 10k\nC1 out gnd_ref 100n\n.op\n.end\n"
    assert "missing_ground" in codes(deck)


def test_lint_02_floating():
    assert "floating_nodes" in codes(BASE.replace(
        ".ac", "R9 float1 float2 10k\n.ac"))


def test_lint_03_dangling():
    assert "dangling_node" in codes(BASE.replace(
        ".ac", "C2 out n_open 10n\n.ac"))


def test_lint_04_shorted_source():
    for deck in (
        "x\nV1 n1 n1 DC 5\nR1 n1 0 10k\n.op\n.end\n",
        "x\nV1 0 0 DC 5\nR1 n1 0 10k\nV2 n1 0 DC 5\n.op\n.end\n",
        "x\nV1 in 0 DC 5\nR9 in 0 0\nR1 in out 10k\nC1 out 0 100n\n.op\n.end\n",
    ):
        assert "shorted_source" in codes(deck), deck


def test_lint_04_negative_control_normal_load_not_flagged():
    # Standalone V1 in 0 DC 5 driving a normal load: must NOT flag.
    assert lint_ir(BASE) == []


def test_lint_05_parallel_sources():
    deck = "x\nV1 n1 0 DC 5\nV2 n1 0 DC 3.3\nR1 n1 out 10k\nC1 out 0 100n\n.op\n.end\n"
    assert "parallel_sources" in codes(deck)


def test_lint_06_inductor_across_source():
    deck = "x\nV1 n1 0 DC 5\nL1 n1 0 10m\nR1 n1 out 10k\nC1 out 0 100n\n.op\n.end\n"
    assert "inductor_across_source" in codes(deck)


def test_lint_07_duplicate_refdes():
    assert "duplicate_refdes" in codes(BASE.replace(
        "C1 out 0 100n", "R1 out 0 100n"))


def test_lint_08_invalid_values():
    for bad in ("R1 in out 0", "R1 in out -1k", "C1 out 0 -10u",
                "R1 in out 10ko"):
        deck = BASE.replace("R1 in out 10k", bad) if bad.startswith("R") \
            else BASE.replace("C1 out 0 100n", bad)
        assert codes(deck) & {"invalid_value", "pin_count"}, bad


def test_lint_09_pin_count():
    assert "pin_count" in codes(BASE.replace("R1 in out 10k", "R1 in out mid 10k"))
    deck = "x\nV1 in 0 DC 5\nQ1 c b 2N2222\nR1 in c 10k\n.op\n.end\n"
    assert "pin_count" in codes(deck)


def test_lint_10_self_loop():
    assert "self_loop" in codes(BASE.replace(
        ".ac", "R9 out out 10k\n.ac"))


def test_lint_11_framing():
    assert "missing_end" in codes(BASE.replace(".end\n", ""))
    deck = BASE.replace(".ac", ".subckt amp a b\nR1 a b 1k\n.ac")
    assert "unclosed_subckt" in codes(deck)
    deck = BASE.replace(".ac", "X1 in out nosuchsub\n.ac")
    assert "undefined_subckt" in codes(deck)


def test_lint_12_bad_analysis():
    assert "bad_analysis" in codes(BASE.replace(
        ".ac dec 10 1 100k", ".ac dec 10 100k 1"))
    assert "bad_analysis" in codes(BASE.replace(
        ".ac dec 10 1 100k", ".tran 0 1m"))
    assert "missing_analysis" in codes(BASE.replace(
        ".ac dec 10 1 100k\n", ""))


# --- runner: assert on the child process, not the sanitizer ---

FAKE_CHILD = textwrap.dedent("""
    import sys, pathlib
    pathlib.Path("child-ran.txt").write_text(" ".join(sys.argv))
    deck = pathlib.Path(sys.argv[-1]).read_text()
    print("FAKE NGSPICE OK", len(deck))
""")


@pytest.fixture()
def fake_exe(tmp_path):
    script = tmp_path / "fake_ngspice.py"
    script.write_text(FAKE_CHILD)
    return [sys.executable, str(script)], tmp_path


def test_runner_argv_and_deck(fake_exe):
    exe, _ = fake_exe
    result = run_netlist(BASE, executable=exe)
    assert "-b" in result.argv and "-n" in result.argv
    assert result.deck == BASE
    assert "FAKE NGSPICE OK" in result.stdout


def test_runner_attack_never_spawns(fake_exe, tmp_path, monkeypatch):
    exe, _ = fake_exe
    monkeypatch.chdir(tmp_path)
    deck = BASE.replace(".end", ".include /etc/hostname\n.end")
    with pytest.raises(SecurityHalt):
        run_netlist(deck, executable=exe)
    assert not list(tmp_path.rglob("child-ran.txt"))


def test_runner_lint_blocks_before_spawn(fake_exe):
    exe, _ = fake_exe
    deck = BASE.replace(".end\n", "")  # missing .end
    with pytest.raises(LintHalt):
        run_netlist(deck, executable=exe)
