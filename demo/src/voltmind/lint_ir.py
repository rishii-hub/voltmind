"""Broken-topology IR linter (Gate 4a, 12 fixtures).

Structural checks on the parsed netlist before simulation. Returns
a list of LintError; empty means the topology is sane enough to hand
to ngspice. Fixture 4 negative control: a standalone voltage source
driving a normal load must NOT be flagged as shorted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sanitizer import logical_lines


@dataclass(frozen=True)
class LintError:
    code: str
    message: str


_VALUE_RE = re.compile(
    r"^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(meg|[tgkmunpf])?$", re.I
)
_SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3,
           "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}

_TWO_NODE = set("RCLVID")
_PIN_COUNT = {"Q": 3, "M": 4, "E": 4, "G": 4, "J": 3, "S": 4}


def parse_spice_value(token: str) -> float | None:
    m = _VALUE_RE.match(token)
    if not m:
        return None
    number, suffix = m.groups()
    return float(number) * _SUFFIX.get((suffix or "").lower(), 1.0)


@dataclass
class Component:
    name: str
    prefix: str
    nodes: list[str]
    rest: list[str]
    line: int


def _parse(netlist: str) -> tuple[list[Component], list[str], list[LintError]]:
    components: list[Component] = []
    directives: list[str] = []
    errors: list[LintError] = []
    title_skipped = False
    in_subckt = False
    in_control = False
    for line_no, text in logical_lines(netlist):
        stripped = text.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if not title_skipped:
            title_skipped = True  # first line is the SPICE title card
            continue
        # inline comment
        stripped = stripped.split(";", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("."):
            directives.append(stripped)
            if stripped.lower().startswith(".subckt"):
                in_subckt = True
            elif stripped.lower().startswith(".ends"):
                in_subckt = False
            elif stripped.lower().startswith(".control"):
                in_control = True
            elif stripped.lower().startswith(".endc"):
                in_control = False
            continue
        if in_subckt or in_control:
            continue  # subcircuit/control internals are not topology
        tokens = stripped.split()
        name = tokens[0]
        prefix = name[0].upper()
        if prefix in _TWO_NODE:
            if len(tokens) < 4:
                errors.append(LintError(
                    "pin_count", f"{name}: needs 2 nodes + value"))
                continue
            if parse_spice_value(tokens[3]) is None and prefix in "RCL":
                errors.append(LintError(
                    "pin_count",
                    f"{name}: expected value after 2 nodes, got {tokens[3]!r} "
                    "(wrong pin count or bad value)"))
                continue
            components.append(Component(
                name, prefix, [t.lower() for t in tokens[1:3]],
                tokens[3:], line_no))
        elif prefix == "B":
            if len(tokens) < 4:
                errors.append(LintError(
                    "pin_count", f"{name}: needs 2 nodes + expression"))
                continue
            components.append(Component(
                name, prefix, [t.lower() for t in tokens[1:3]],
                tokens[3:], line_no))
        elif prefix in _PIN_COUNT:
            need = _PIN_COUNT[prefix]
            if len(tokens) < need + 2:  # name + nodes + model
                errors.append(LintError(
                    "pin_count",
                    f"{name}: needs {need} nodes + model, got {tokens[1:]}"))
                continue
            components.append(Component(
                name, prefix, [t.lower() for t in tokens[1:1 + need]],
                tokens[1 + need:], line_no))
        elif prefix == "X":
            if len(tokens) < 3:
                errors.append(LintError(
                    "pin_count", f"{name}: needs nodes + subcircuit name"))
                continue
            components.append(Component(
                name, prefix, [t.lower() for t in tokens[1:-1]],
                tokens[-1:], line_no))
        else:
            errors.append(LintError(
                "unknown_device", f"{name}: unknown device prefix {prefix!r}"))
    return components, directives, errors


def lint_ir(netlist: str) -> list[LintError]:
    components, directives, errors = _parse(netlist)
    lowered_directives = [d.lower() for d in directives]

    # 11. framing
    if not any(d.startswith(".end") and not d.startswith(".endc")
               and not d.startswith(".ends") for d in lowered_directives):
        errors.append(LintError("missing_end", "netlist has no .end"))
    subckts_defined = {
        d.split()[1] for d in lowered_directives
        if d.startswith(".subckt") and len(d.split()) > 1
    }
    if len([d for d in lowered_directives if d.startswith(".subckt")]) > \
            len([d for d in lowered_directives if d.startswith(".ends")]):
        errors.append(LintError("unclosed_subckt", ".subckt without .ends"))
    for comp in components:
        if comp.prefix == "X" and comp.rest and \
                comp.rest[0].lower() not in subckts_defined:
            errors.append(LintError(
                "undefined_subckt",
                f"{comp.name}: subcircuit {comp.rest[0]!r} not defined"))

    # 7. duplicate refdes
    seen: set[str] = set()
    for comp in components:
        key = comp.name.lower()
        if key in seen:
            errors.append(LintError(
                "duplicate_refdes", f"{comp.name}: duplicate reference"))
        seen.add(key)

    # node graph
    node_degree: dict[str, int] = {}
    adjacency: dict[str, set[str]] = {}
    for comp in components:
        for node in comp.nodes:
            node_degree[node] = node_degree.get(node, 0) + 1
            adjacency.setdefault(node, set())
        for a in comp.nodes:
            for b in comp.nodes:
                if a != b:
                    adjacency[a].add(b)

    # 1. missing ground
    if components and "0" not in node_degree:
        errors.append(LintError("missing_ground", "no connection to node 0"))

    # 2. floating subcircuit (graph component without ground)
    if "0" in adjacency:
        reached, stack = set(), ["0"]
        while stack:
            node = stack.pop()
            if node in reached:
                continue
            reached.add(node)
            stack.extend(adjacency.get(node, ()))
        floating = sorted(set(adjacency) - reached)
        if floating:
            errors.append(LintError(
                "floating_nodes",
                f"nodes not connected to ground: {floating}"))

    # 3. dangling single-pin nodes
    for node, degree in sorted(node_degree.items()):
        if degree == 1 and node != "0":
            errors.append(LintError(
                "dangling_node", f"node {node!r} has a single connection"))

    # 8. invalid values; 10. self-loop passives; 4. shorted sources
    voltage_sources = [c for c in components if c.prefix == "V"]
    for comp in components:
        if comp.prefix in "RCL" and comp.rest:
            value = parse_spice_value(comp.rest[0])
            if value is None:
                errors.append(LintError(
                    "invalid_value",
                    f"{comp.name}: unparseable value {comp.rest[0]!r}"))
            elif value <= 0:
                errors.append(LintError(
                    "invalid_value",
                    f"{comp.name}: value must be > 0, got {comp.rest[0]!r}"))
        if comp.prefix in "RCL" and len(comp.nodes) == 2 \
                and comp.nodes[0] == comp.nodes[1]:
            errors.append(LintError(
                "self_loop", f"{comp.name}: both terminals on {comp.nodes[0]!r}"))
    for vs in voltage_sources:
        if len(vs.nodes) == 2 and vs.nodes[0] == vs.nodes[1]:
            errors.append(LintError(
                "shorted_source",
                f"{vs.name}: both terminals on {vs.nodes[0]!r}"))
        for comp in components:
            if comp.prefix == "R" and comp.rest:
                value = parse_spice_value(comp.rest[0])
                if value == 0 and set(comp.nodes) == set(vs.nodes):
                    errors.append(LintError(
                        "shorted_source",
                        f"{vs.name}: paralleled by zero-ohm {comp.name}"))

    # 5. parallel voltage sources; 6. inductor directly across source
    for i, a in enumerate(voltage_sources):
        for b in voltage_sources[i + 1:]:
            if set(a.nodes) == set(b.nodes):
                errors.append(LintError(
                    "parallel_sources",
                    f"{a.name} and {b.name} in parallel (zero-impedance loop)"))
        for comp in components:
            if comp.prefix == "L" and set(comp.nodes) == set(a.nodes):
                errors.append(LintError(
                    "inductor_across_source",
                    f"{comp.name} directly across {a.name} (DC short)"))

    # 12. analysis commands
    has_analysis = False
    for directive in lowered_directives:
        tokens = directive.split()
        if tokens[0] == ".ac" and len(tokens) >= 5:
            has_analysis = True
            fstart, fstop = parse_spice_value(tokens[3]), parse_spice_value(tokens[4])
            if fstart is None or fstop is None or fstart >= fstop or fstart <= 0:
                errors.append(LintError(
                    "bad_analysis", f".ac needs 0 < fstart < fstop: {directive}"))
        elif tokens[0] == ".tran" and len(tokens) >= 3:
            has_analysis = True
            tstep, tstop = parse_spice_value(tokens[1]), parse_spice_value(tokens[2])
            if tstep is None or tstop is None or tstep <= 0 or tstep > tstop:
                errors.append(LintError(
                    "bad_analysis",
                    f".tran needs 0 < tstep <= tstop: {directive}"))
        elif tokens[0] in (".dc", ".op"):
            has_analysis = True
    if components and not has_analysis:
        errors.append(LintError(
            "missing_analysis", "no .ac/.tran/.dc/.op analysis command"))

    return errors
