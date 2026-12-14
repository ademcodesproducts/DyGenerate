"""Our own checkers, used to score every response from every generator.

Scoring never calls a generator's own verifier, so it cannot differ by generator. The generators'
verifiers are only used in cross_check(), to find disagreements before the pilot runs.

    python verify.py --size pilot     # cross-check every eval item of that size (WSL: needs reasoning-gym,
                                      # external/SynLogic and external/TinyZero)
"""

import argparse
import contextlib
import json
import copy
import importlib.util
import io
import random
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import config

# ---------------------------------------------------------------- Futoshiki


def check_futoshiki(puzzle, grid):
    """1 if grid solves the canonical puzzle, else 0."""
    n = puzzle["n"]
    if (
        not isinstance(grid, list)
        or len(grid) != n
        or any(not isinstance(row, list) or len(row) != n for row in grid)
    ):
        return 0
    full = set(range(1, n + 1))
    if any(set(row) != full for row in grid):
        return 0
    if any({grid[r][c] for r in range(n)} != full for c in range(n)):
        return 0
    if any(grid[r][c] != v for r, c, v in puzzle["givens"]):
        return 0
    if any(not grid[a[0]][a[1]] < grid[b[0]][b[1]] for a, b in puzzle["lt"]):
        return 0
    return 1


# ---------------------------------------------------------------- Countdown

_TOKEN = re.compile(r"\s*(?:(\d+)|(.))")


class ExpressionError(ValueError):
    pass


def _tokenize(expr):
    tokens = []
    for number, other in _TOKEN.findall(expr):
        if number:
            tokens.append(("num", int(number)))
        elif other in "+-*/()":
            tokens.append(("op", other))
        elif other.strip():
            raise ExpressionError(f"character not allowed: {other!r}")
    return tokens


def evaluate_expression(expr):
    """Exact value (Fraction) and the integer literals used, from a small recursive-descent parser.

    Grammar: expr := term (('+'|'-') term)* ; term := unary (('*'|'/') unary)* ;
             unary := '-' unary | atom ; atom := number | '(' expr ')'
    Anything else raises ExpressionError. Python's eval is never used.
    """
    tokens = _tokenize(expr)
    if not tokens:
        raise ExpressionError("empty expression")
    pos = 0
    used = []

    def peek():
        return tokens[pos] if pos < len(tokens) else (None, None)

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def parse_expr():
        value = parse_term()
        while peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            rhs = parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def parse_term():
        value = parse_unary()
        while peek() in (("op", "*"), ("op", "/")):
            op = take()[1]
            rhs = parse_unary()
            if op == "*":
                value = value * rhs
            elif rhs == 0:
                raise ExpressionError("division by zero")
            else:
                value = value / rhs
        return value

    def parse_unary():
        if peek() == ("op", "-"):
            take()
            return -parse_unary()
        return parse_atom()

    def parse_atom():
        kind, val = peek()
        if kind == "num":
            take()
            used.append(val)
            return Fraction(val)
        if (kind, val) == ("op", "("):
            take()
            value = parse_expr()
            if peek() != ("op", ")"):
                raise ExpressionError("missing closing parenthesis")
            take()
            return value
        raise ExpressionError(f"unexpected token {val!r}")

    value = parse_expr()
    if pos != len(tokens):
        raise ExpressionError("trailing tokens")
    return value, used


def check_countdown(numbers, target, expr, use_all=None):
    """1 if expr reaches target exactly using the given numbers, else 0.

    use_all=True: every number exactly once (TinyZero and Reasoning Gym rule).
    use_all=False: each number at most once.
    """
    if use_all is None:
        use_all = config.COUNTDOWN_USE_ALL_NUMBERS
    if not isinstance(expr, str):
        return 0
    try:
        value, used = evaluate_expression(expr)
    except ExpressionError:
        return 0
    available = sorted(numbers)
    if use_all:
        if sorted(used) != available:
            return 0
    else:
        pool = list(available)
        for x in used:
            if x not in pool:
                return 0
            pool.remove(x)
    return int(value == target)


def check_item(item, answer):
    """Score a parsed answer against an item with our checker."""
    if answer is None:
        return 0
    if item["task"] == "futoshiki":
        return check_futoshiki(item["puzzle"], answer)
    if item["task"] == "countdown":
        return check_countdown(
            item["puzzle"]["numbers"], item["puzzle"]["target"], answer
        )
    raise ValueError(f"unknown task {item['task']}")


# ---------------------------------------------------------------- Cross-check against generator verifiers


def _broken_futoshiki(grid, rng):
    """A few deliberately wrong grids: one changed cell, two swapped cells in a row, a transposed grid."""
    n = len(grid)
    out = []
    g = copy.deepcopy(grid)
    r, c = rng.randrange(n), rng.randrange(n)
    g[r][c] = g[r][c] % n + 1
    out.append(g)
    g = copy.deepcopy(grid)
    r = rng.randrange(n)
    c1, c2 = rng.sample(range(n), 2)
    g[r][c1], g[r][c2] = g[r][c2], g[r][c1]
    out.append(g)
    out.append([list(col) for col in zip(*grid)])
    return out


def _broken_countdown(expr, numbers, rng):
    """A few deliberately wrong expressions: a changed number, an extra number, a changed operator.

    Using only some of the numbers is not among them; tests/test_verify.py probes it directly."""
    out = []
    literals = re.findall(r"\d+", expr)
    if literals:
        lit = rng.choice(literals)
        out.append(expr.replace(lit, str(int(lit) + 1), 1))
    out.append(f"({expr}) + {numbers[0]}")
    ops = [m.start() for m in re.finditer(r"[+\-*/]", expr)]
    if ops:
        i = rng.choice(ops)
        new = {"+": "-", "-": "+", "*": "+", "/": "*"}[expr[i]]
        out.append(expr[:i] + new + expr[i + 1 :])
    return out


def _synlogic_verifier():
    sys.path.insert(0, str(config.SYNLOGIC_DIR))
    from base.data import Data
    from games.tasks.futoshiki.scripts.futoshiki_verifier import FutoshikiVerifier

    verifier = FutoshikiVerifier()

    def verdict(item, grid):
        native = item["native"]
        data = Data(
            question=native["question"],
            answer=native["answer"],
            metadata=native["metadata"],
        )
        text = "[[" + ",".join(" ".join(str(v) for v in row) for row in grid) + "]]"
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # SynLogic prints every failure reason
            return int(bool(verifier.verify(data, text)))

    return verdict


def _rg_verifier(task):
    import reasoning_gym

    dataset = reasoning_gym.create_dataset(task, size=1, seed=0)

    def verdict(item, answer):
        if task == "futoshiki":
            # Reasoning Gym's oracle text is the solved board in its own layout; render ours the same way.
            text = dataset._puzzle_to_string(
                answer,
                {
                    ((a, b), (c, d)): s
                    for a, b, c, d, s in item["native"]["metadata"]["constraints"]
                },
            )
        else:
            text = answer
        return int(dataset.score_answer(text, item["native"]) >= 0.999)

    return verdict


def _tinyzero_verifier():
    path = config.TINYZERO_DIR / "verl" / "utils" / "reward_score" / "countdown.py"
    spec = importlib.util.spec_from_file_location("tinyzero_countdown", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def verdict(item, expr):
        text = f"Assistant: <answer>{expr}</answer>"
        truth = {
            "target": item["puzzle"]["target"],
            "numbers": item["puzzle"]["numbers"],
        }
        with contextlib.redirect_stdout(io.StringIO()):  # TinyZero prints 1 in 64 calls
            return int(module.compute_score(text, truth) == 1.0)

    return verdict


def cross_check(items, per_generator=100, seed=0, verifiers=None):
    """Compare our verdict with the generator's own verifier on correct and broken answers.

    per_generator: items sampled per generator; None checks every item.
    verifiers: {(task, generator): verdict function}, replacing the generators' own (for tests).
    Returns (disagreements, checked, tally):
      disagreements  list of dicts; every one must be explained before the pilot
      checked        {(task, generator): answers checked}
      tally          {(task, generator): Counter of (kind, ours, theirs)}, kind "reference" for the
                     item's own answer and "broken" for a deliberately changed one (which may still be
                     right by chance: then ours is 1)
    """
    rng = random.Random(seed)
    by_gen = {}
    for item in items:
        by_gen.setdefault((item["task"], item["generator"]), []).append(item)
    factories = {
        ("futoshiki", "synlogic"): _synlogic_verifier,
        ("futoshiki", "reasoning_gym"): lambda: _rg_verifier("futoshiki"),
        ("countdown", "reasoning_gym"): lambda: _rg_verifier("countdown"),
        ("countdown", "tinyzero"): _tinyzero_verifier,
    }
    disagreements, checked, tally = [], {}, {}
    for key, group in by_gen.items():
        theirs = verifiers[key] if verifiers else factories[key]()
        k = len(group) if per_generator is None else min(per_generator, len(group))
        sample = rng.sample(group, k)
        checked[key], tally[key] = 0, Counter()
        for item in sample:
            ref = item["answer"]
            if item["task"] == "futoshiki":
                candidates = [ref] + _broken_futoshiki(ref, rng)
            else:
                candidates = [ref] + _broken_countdown(
                    ref, item["puzzle"]["numbers"], rng
                )
            for j, cand in enumerate(candidates):
                kind = "reference" if j == 0 else "broken"
                ours, other = check_item(item, cand), theirs(item, cand)
                checked[key] += 1
                tally[key][(kind, ours, other)] += 1
                if ours != other:
                    disagreements.append(
                        {
                            "task": key[0],
                            "generator": key[1],
                            "id": item["id"],
                            "kind": kind,
                            "answer": cand,
                            "ours": ours,
                            "theirs": other,
                        }
                    )
    return disagreements, checked, tally


def main():
    import items

    ap = argparse.ArgumentParser(description="Cross-check our checkers against the generators' verifiers.")
    ap.add_argument("--size", default="pilot")
    ap.add_argument("--generators", nargs="*", help="task:generator keys (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=config.RESULTS_DIR / "crosscheck_disagreements.json")
    args = ap.parse_args()

    its = [
        it
        for path in sorted(config.ITEMS_DIR.glob(f"*_eval_{args.size}.jsonl"))
        for it in items.read_jsonl(path)
        if not args.generators or f"{it['task']}:{it['generator']}" in args.generators
    ]
    dis, checked, tally = cross_check(its, per_generator=None, seed=args.seed)
    print("task | generator | items | answers | reference agree/disagree | broken agree/disagree"
          " | broken still right (ours=1)")
    for key in sorted(checked):
        t = tally[key]
        agree = {k: sum(n for (kd, o, th), n in t.items() if kd == k and o == th) for k in ("reference", "broken")}
        total = {k: sum(n for (kd, _, _), n in t.items() if kd == k) for k in ("reference", "broken")}
        lucky = sum(n for (kd, o, _), n in t.items() if kd == "broken" and o == 1)
        print(f"{key[0]} | {key[1]} | {total['reference']} | {checked[key]} | "
              f"{agree['reference']}/{total['reference'] - agree['reference']} | "
              f"{agree['broken']}/{total['broken'] - agree['broken']} | {lucky}")
        print("   ", dict(sorted(t.items())))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dis, indent=1, default=str), encoding="utf-8")
    print(f"{len(dis)} disagreements, written to {args.out}")


if __name__ == "__main__":
    main()
