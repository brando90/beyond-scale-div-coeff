#!/usr/bin/env python3
"""Replay Experiment 20 with Python's standard library and local Git objects."""
import argparse
import itertools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
import subprocess


HERE = Path(__file__).resolve().parent
SOURCE = "9bbf6ebe174c741e1c1dcc58109bb99d292f3e60"
ARCHIVE = "experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026"
SUMMARIES = {
    "Primary (mixed embedding hardware)": "summary.json",
    "Sensitivity (all embeddings on H200)": "summary_sensitivity_h200_m8.json",
}
PAIRS = {1: "Court opinions + NIH grant abstracts", 2: "Hacker News + GitHub"}
LEVELS = range(1, 9)
UNITS = tuple(itertools.product(PAIRS, range(3)))
RULES = ("A", "B", "Average")
COMPARISONS = (("B", "A"), ("Average", "A"), ("Average", "B"))
STABLE_RHO = 0.7
ARCHIVE_TESTS = {"H1_beats_random", "H2_beats_unigram_entropy", "H3_validity_beyond_lexical"}


@dataclass(frozen=True)
class Candidate:
    m: int
    a: float
    b: float
    loss: float


@dataclass(frozen=True)
class Choice:
    level: int
    loss: float
    regret: float
    excess: float


@dataclass(frozen=True)
class Unit:
    pair: int
    replicate: int
    best_level: int
    uniform_regret: float
    choices: dict[str, Choice]
    pearson: float | None
    spearman: float | None
    kendall: float | None
    abs_difference: float
    bias: float

    @property
    def levels(self):
        return tuple(self.choices[rule].level for rule in RULES)

    @property
    def stable(self):
        return self.spearman is not None and self.spearman >= STABLE_RHO


def read_summary(filename):
    result = subprocess.run(
        ["git", "-C", str(HERE.parents[1]), "show", f"{SOURCE}:{ARCHIVE}/{filename}"],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"Local Git archive unavailable for {filename} at {SOURCE}")
    return json.loads(result.stdout)


def finite(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def parse_candidates(summary):
    """Require the full candidate grid and check archived score means."""
    cells = {}
    for row in summary["rows"]:
        pair, replicate, level = key = tuple(row[name] for name in ("pair", "r", "m"))
        if any(type(k) is not int for k in key) or (pair, replicate) not in UNITS or level not in LEVELS:
            raise ValueError(f"Unexpected candidate {key}")
        if key in cells:
            raise ValueError(f"Duplicate candidate {key}")
        distances = row["dist12"]
        if len(distances) != 12 or any(len(line) != 12 for line in distances):
            raise ValueError(f"Expected a 12 by 12 distance matrix for {key}")
        scores = []
        for draw, indices in (("A", range(8)), ("B", range(8, 12))):
            field = f"t2v_{draw}"
            score = finite(row[field], field)
            reconstructed = mean(
                finite(distances[i][j], field) for i, j in itertools.combinations(indices, 2)
            )
            if not math.isclose(score, reconstructed, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{field} disagrees with archived distances for {key}")
            scores.append(score)
        cells[key] = Candidate(level, *scores, finite(row["ce"], "ce"))
    missing = [(p, r, m) for p, r in UNITS for m in LEVELS if (p, r, m) not in cells]
    if missing:
        raise ValueError(f"Incomplete candidate archive. Missing {missing}")
    return cells


def check_hardware(primary, sensitivity):
    for key, candidate in primary.items():
        counterpart = sensitivity[key]
        if candidate.loss != counterpart.loss:
            raise ValueError(f"Cross-entropy changed between hardware summaries for {key}")
        if candidate != counterpart and candidate.m != 8:
            raise ValueError(f"Task2Vec changed outside m = 8 for {key}")


def pearson(xs, ys):
    x_mean, y_mean = mean(xs), mean(ys)
    xs = [x - x_mean for x in xs]
    ys = [y - y_mean for y in ys]
    denominator = math.sqrt(math.fsum(x * x for x in xs) * math.fsum(y * y for y in ys))
    return math.fsum(x * y for x, y in zip(xs, ys)) / denominator if denominator else None


def ranks(values):
    """One-based ranks, averaging ties."""
    groups = itertools.groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__)
    ranked = [0.0] * len(values)
    start = 1
    for _, members in groups:
        positions = list(members)
        end = start + len(positions) - 1
        for position in positions:
            ranked[position] = (start + end) / 2
        start = end + 1
    return ranked


def kendall_tau_b(xs, ys):
    numerator = x_ordered = y_ordered = 0
    for i, j in itertools.combinations(range(len(xs)), 2):
        x_sign = (xs[i] > xs[j]) - (xs[i] < xs[j])
        y_sign = (ys[i] > ys[j]) - (ys[i] < ys[j])
        numerator += x_sign * y_sign
        x_ordered += abs(x_sign)
        y_ordered += abs(y_sign)
    denominator = math.sqrt(x_ordered * y_ordered)
    return numerator / denominator if denominator else None


def analyze_unit(pair, replicate, candidates):
    best = min(candidates, key=lambda c: (c.loss, c.m))
    uniform = next(c for c in candidates if c.m == 8)
    choices = {}
    for rule, score in (
        ("A", lambda c: c.a),
        ("B", lambda c: c.b),
        ("Average", lambda c: (c.a + c.b) / 2),
    ):
        pick = max(candidates, key=lambda c: (score(c), -c.m))
        choices[rule] = Choice(pick.m, pick.loss, pick.loss - best.loss, pick.loss - uniform.loss)
    a, b = zip(*((c.a, c.b) for c in candidates))
    differences = [y - x for x, y in zip(a, b)]
    return Unit(
        pair, replicate, best.m, uniform.loss - best.loss, choices,
        pearson(a, b), pearson(ranks(a), ranks(b)), kendall_tau_b(a, b),
        mean(map(abs, differences)), mean(differences),
    )


def verify_original(summary, units):
    """Check the draw-A replay against the recorded comparison and failed gate."""
    keys = [(unit.pair, unit.replicate) for unit in units]
    rows = summary["descriptive"]["units"]
    recorded = {(row["pair"], row["r"]): row["t2v_pick"] for row in rows}
    if len(rows) != len(units) or recorded != {key: unit.levels[0] for key, unit in zip(keys, units)}:
        raise ValueError("Draw A picks differ from Experiment 19")
    tests = summary["tests"]
    excess = [unit.choices["A"].excess for unit in units]
    uniform_test = tests["H1_beats_random"]
    if (uniform_test["delta"] != excess or uniform_test["n"] != len(units)
            or uniform_test["wins"] != sum(value < 0 for value in excess)
            or not math.isclose(uniform_test["estimate"], mean(excess), rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Draw A uniform comparison differs from Experiment 19")
    gate = summary["gate"]
    rho = [unit.spearman for unit in units]
    if (None in rho or len(gate["rho_AB"]) != len(units)
            or any(not math.isclose(x, y, rel_tol=0, abs_tol=1e-12) for x, y in zip(rho, gate["rho_AB"]))
            or not math.isclose(median(rho), gate["median"], rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Draw A/B rank correlations differ from Experiment 19")
    if (gate["passed"] is not False or (median(rho) >= 0.7 and sum(x >= 0.5 for x in rho) >= 5)
            or tests.keys() != ARCHIVE_TESTS or any(t["supported"] is not False for t in tests.values())):
        raise ValueError("Unexpected change to Experiment 19 gate or support decisions")


@dataclass(frozen=True)
class Change:
    n: int
    conditional_mean: float | None
    contribution: float


def decompose(units, new, reference):
    groups = {"switched": [], "unchanged": []}
    for unit in units:
        before, after = unit.choices[reference], unit.choices[new]
        group = "unchanged" if before.level == after.level else "switched"
        groups[group].append(after.loss - before.loss)
    return {
        group: Change(len(values), mean(values) if values else None, sum(values) / len(units))
        for group, values in groups.items()
    }


def fmt(value, digits=3, signed=False):
    if value is None:
        return "—"
    if round(value, digits) == 0:
        value = 0.0
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def signed(value):
    return fmt(value, signed=True)


def yes(value):
    return "yes" if value else "no"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def unit_loss_rows(units):
    for unit in units:
        row = [unit.pair, unit.replicate, unit.best_level, fmt(unit.uniform_regret)]
        for choice in unit.choices.values():
            row.extend([choice.level, fmt(choice.regret), signed(choice.excess)])
        yield row


def unit_agreement_rows(units):
    for unit in units:
        a, b, avg = unit.levels
        yield [
            unit.pair, unit.replicate, yes(a == b), yes(a == avg), yes(b == avg), yes(a == b == avg),
            fmt(unit.pearson), fmt(unit.spearman), fmt(unit.kendall),
            fmt(unit.abs_difference, digits=5), fmt(unit.bias, digits=5, signed=True),
        ]


def agreement_counts(scope, units):
    a, b, avg = zip(*(unit.levels for unit in units))
    unanimous = [unit for unit in units if len(set(unit.levels)) == 1]
    stable = [unit for unit in units if unit.stable]
    stable_unanimous = [unit for unit in unanimous if unit.stable]
    return [
        scope, len(units),
        sum(x == y for x, y in zip(a, b)),
        sum(x == y for x, y in zip(a, avg)),
        sum(x == y for x, y in zip(b, avg)),
        len(unanimous), len(stable), len(stable_unanimous),
        sum(unit.choices["A"].excess > 0 for unit in stable_unanimous),
        sum(unit.choices["A"].regret > 0 for unit in unanimous),
        sum(unit.choices["A"].excess > 0 for unit in unanimous),
    ]


def scope_loss_rows(scope, units):
    for rule in RULES:
        choices = [unit.choices[rule] for unit in units]
        yield [
            scope, rule, len(units), fmt(mean(unit.uniform_regret for unit in units)),
            fmt(mean(c.regret for c in choices)), signed(mean(c.excess for c in choices)),
            sum(c.excess < 0 for c in choices), sum(c.excess == 0 for c in choices),
            sum(c.excess > 0 for c in choices),
        ]


def change_rows(scope, units):
    for new, ref in COMPARISONS:
        changes = decompose(units, new, ref)
        switched, unchanged = changes["switched"], changes["unchanged"]
        same_choices = [
            u.choices[new] for u in units if u.choices[new].level == u.choices[ref].level
        ]
        yield [
            scope, f"{new} − {ref}", len(units), switched.n,
            signed(switched.conditional_mean), signed(switched.contribution), unchanged.n,
            signed(unchanged.conditional_mean), signed(unchanged.contribution),
            signed(switched.contribution + unchanged.contribution),
            fmt(mean(c.regret for c in same_choices) if same_choices else None),
            signed(mean(c.excess for c in same_choices) if same_choices else None),
        ]


def hardware_tables(title, filename, units):
    scopes = [("Pooled", units)]
    scopes.extend((f"Pair {pair}", [u for u in units if u.pair == pair]) for pair in PAIRS)
    rho = [unit.spearman for unit in units]
    return [
        f"## {title}",
        f"Input: `{filename}`. Original gate failed (median Spearman {fmt(median(rho))}, "
        f"{sum(value >= 0.5 for value in rho)}/6 at or above 0.5). H1, H2 and H3 remain unsupported.",
        "### Unit choices and losses",
        table(
            ["Pair", "Rep", "Best m", "Uniform regret", "A m", "A regret", "A vs uniform",
             "B m", "B regret", "B vs uniform", "Avg m", "Avg regret", "Avg vs uniform"],
            unit_loss_rows(units),
        ),
        "### Unit agreement",
        table(
            ["Pair", "Rep", "A=B", "A=Avg", "B=Avg", "All equal", "Pearson r", "Spearman ρ",
             "Kendall τ-b", "A/B abs. diff.", "B−A bias"],
            unit_agreement_rows(units),
        ),
        "### Agreement counts",
        table(
            ["Scope", "n", "A=B", "A=Avg", "B=Avg", "All equal", "Stable", "Stable & all equal",
             "Stable & all equal & worse than uniform", "All equal & regret > 0",
             "All equal & worse than uniform"],
            (agreement_counts(scope, members) for scope, members in scopes),
        ),
        "### Mean selection losses",
        table(
            ["Scope", "Rule", "n", "Uniform regret", "Regret", "Loss vs uniform",
             "Wins vs uniform", "Ties", "Losses vs uniform"],
            itertools.chain.from_iterable(scope_loss_rows(*scope) for scope in scopes),
        ),
        "### Paired loss change",
        table(
            ["Scope", "Rule change", "n", "Switched n", "Switched mean change", "Switched contribution",
             "Unchanged n", "Unchanged mean change", "Unchanged contribution", "Total mean change",
             "Unchanged mean regret", "Unchanged mean loss vs uniform"],
            itertools.chain.from_iterable(change_rows(*scope) for scope in scopes),
        ),
    ]


def build_report():
    summaries = {name: read_summary(name) for name in SUMMARIES.values()}
    primary, sensitivity = (parse_candidates(summary) for summary in summaries.values())
    check_hardware(primary, sensitivity)
    sections = [
        "# Experiment 20 measurements, 01-01-2027",
        f"As of 01-01-2027. Generated by `replay.py` from Experiment 19 at `{SOURCE}`. "
        "Each summary covers the same 48 candidates in six pair–replicate units. "
        f"Pair 1 is {PAIRS[1]}. Pair 2 is {PAIRS[2]}.",
        "Loss, regret and loss changes are in nats. Positive excess and regret indicate worse choices. "
        "The uniform reference is m = 8. Stable denotes within-unit Spearman ρ ≥ 0.7. "
        "Score differences are on the Task2Vec scale and averaged over eight levels. "
        "Each contribution divides its group's summed changes by the full scope's n. "
        "An em dash indicates an undefined statistic. The leave-one-pair-out means are the two pair rows.",
    ]
    for (title, filename), cells in zip(SUMMARIES.items(), (primary, sensitivity)):
        units = [
            analyze_unit(pair, rep, [cells[pair, rep, level] for level in LEVELS])
            for pair, rep in UNITS
        ]
        verify_original(summaries[filename], units)
        sections.extend(hardware_tables(title, filename, units))
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed measurements")
    args = parser.parse_args()
    try:
        report = build_report()
        if args.check:
            if (HERE / "measurements.md").read_bytes() != report.encode("utf-8"):
                parser.exit(1, "Generated measurements differ from measurements.md\n")
            print("Replay matches measurements.md (48 candidates × 2 summaries, 6 units each).")
        else:
            print(report, end="")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    main()
