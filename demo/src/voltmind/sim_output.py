"""Parse ngspice batch stdout (.print tables and scalar prints)."""

from __future__ import annotations

import re


def parse_scalar(stdout: str, name: str) -> float:
    """Find 'v(out) = 2.500000e+00' style scalar print."""
    pattern = re.compile(
        re.escape(name) + r"\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    )
    m = pattern.search(stdout)
    if not m:
        raise ValueError(f"scalar {name!r} not found in ngspice output")
    return float(m.group(1))


def parse_table(stdout: str) -> list[list[float]]:
    """Rows of a .print table: [index, x, y1, y2, ...] -> [[x, y1, ...]].

    Header/footer lines are skipped; only rows whose first token is an
    integer index and whose remaining tokens are all numeric count.
    """
    rows: list[list[float]] = []
    for line in stdout.splitlines():
        tokens = line.split()
        if len(tokens) < 3:
            continue
        try:
            int(tokens[0])
            values = [float(t) for t in tokens[1:]]
        except ValueError:
            continue
        rows.append(values)
    if not rows:
        raise ValueError("no .print table rows found in ngspice output")
    return rows


def value_at_x(rows: list[list[float]], x: float, col: int = 1) -> float:
    """Interpolate column `col` (1-based within row) at x (log-x aware)."""
    import math

    if x <= rows[0][0]:
        return rows[0][col]
    if x >= rows[-1][0]:
        return rows[-1][col]
    for (x0, *rest0), (x1, *rest1) in zip(rows, rows[1:]):
        if x0 <= x <= x1:
            y0, y1 = rest0[col - 1], rest1[col - 1]
            if x0 > 0 and x1 > 0:
                t = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            else:
                t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    raise ValueError(f"x={x} outside table range")


def cutoff_frequency(rows: list[list[float]], col: int = 1,
                     lowpass: bool = True) -> float:
    """-3dB frequency from an AC magnitude table (log interpolation)."""
    import math

    mags = [r[col] for r in rows]
    ref = mags[0] if lowpass else mags[-1]
    target = ref / math.sqrt(2)
    for (x0, *r0), (x1, *r1) in zip(rows, rows[1:]):
        y0, y1 = r0[col - 1], r1[col - 1]
        crossed = (y0 >= target >= y1) if lowpass else (y0 <= target <= y1)
        if crossed and y0 != y1:
            t = (math.log(target) - math.log(y0)) / (math.log(y1) - math.log(y0))
            return math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0)))
    raise ValueError("no -3dB crossing in AC table")


def average_after(rows: list[list[float]], t_start: float,
                  col: int = 1) -> float:
    vals = [r[col] for r in rows if r[0] >= t_start]
    if not vals:
        raise ValueError("no rows after t_start")
    return sum(vals) / len(vals)


def oscillation_frequency(rows: list[list[float]], col: int = 1,
                          threshold: float | None = None) -> float:
    """Frequency from rising threshold crossings in a transient table."""
    vals = [r[col] for r in rows]
    if threshold is None:
        threshold = (max(vals) + min(vals)) / 2
    crossings: list[float] = []
    for (t0, *r0), (t1, *r1) in zip(rows, rows[1:]):
        y0, y1 = r0[col - 1], r1[col - 1]
        if y0 < threshold <= y1 and y1 != y0:
            crossings.append(t0 + (threshold - y0) / (y1 - y0) * (t1 - t0))
    if len(crossings) < 2:
        raise ValueError(
            f"only {len(crossings)} rising crossings; not oscillating?")
    periods = [b - a for a, b in zip(crossings, crossings[1:])]
    return 1.0 / (sum(periods) / len(periods))
