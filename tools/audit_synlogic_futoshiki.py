"""Audit SynLogic's Futoshiki data: which puzzles are solvable, how many solutions they have, and whether the stored
answer passes SynLogic's own verifier (docs/repro_synlogic.md section 3).

    python tools/audit_synlogic_futoshiki.py FILE.parquet [FILE.parquet ...] [--exhaustive]

FILE is a SynLogic parquet file (e.g. the training set in HARNESS_SHARED/external/training_sets/, or the Hugging Face
easy/hard validation splits). Rows whose data_source is "futoshiki" or "val/futoshiki" are audited; the rest are
skipped. Per puzzle:
- solutions: our solver's count (solve.py), capped at --limit;
- stored_ok: whether SynLogic's FutoshikiVerifier accepts the row's stored answer;
- with --exhaustive (boards up to 5x5): how many of all Latin squares SynLogic's verifier accepts. It must equal
  `solutions`; a mismatch is reported and makes the exit status 1.
Read only: it writes nothing. Needs pandas and the SynLogic clone at config.SYNLOGIC_DIR.
"""

import argparse
import contextlib
import io
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import solve  # noqa: E402

MAX_EXHAUSTIVE_N = 5  # 161,280 Latin squares at 5x5; 812,851,200 at 6x6


def synlogic_verifier():
    if str(config.SYNLOGIC_DIR) not in sys.path:
        sys.path.insert(0, str(config.SYNLOGIC_DIR))
    from base.data import Data
    from games.tasks.futoshiki.scripts.futoshiki_verifier import FutoshikiVerifier

    verifier = FutoshikiVerifier()

    def accepts(game_data, grid):
        data = Data.from_json_dict(game_data)
        text = "[[" + ",".join(" ".join(str(v) for v in row) for row in grid) + "]]"
        with contextlib.redirect_stdout(io.StringIO()):  # SynLogic prints every failure reason
            return bool(verifier.verify(data, text))

    return accepts


def puzzle_from_game_data(game_data):
    """Our canonical puzzle (n, givens, lt) from a SynLogic row: givens read from the question's grid at the
    prefilled coordinates (as SynLogic's verifier reads them), inequalities from the metadata."""
    md = game_data["metadata"]
    n = md["grid_size"]
    grid_lines = game_data["question"].split("Current puzzle:")[1].strip().split("\n")[:n]
    givens = [[r, c, int(grid_lines[r].split()[c])] for r, c in md["prefilled_coords"]]
    lt = [[list(a), list(b)] if sign == "<" else [list(b), list(a)] for a, b, sign in md["constraints"]]
    return {"n": n, "givens": givens, "lt": lt}


def latin_squares(n):
    rows = list(itertools.permutations(range(1, n + 1)))

    def extend(chosen):
        if len(chosen) == n:
            yield [list(r) for r in chosen]
            return
        for row in rows:
            if all(row[c] != prev[c] for prev in chosen for c in range(n)):
                yield from extend(chosen + [row])

    yield from extend([])


def audit_row(game_data, accepts, limit=1000, exhaustive=False):
    puzzle = puzzle_from_game_data(game_data)
    n = puzzle["n"]
    count, _ = solve.solve_futoshiki(puzzle, limit=limit)
    out = {
        "n": n,
        "givens": len(puzzle["givens"]),
        "inequalities": len(puzzle["lt"]),
        "solutions": count,
        "stored_ok": accepts(game_data, game_data["answer"]),
    }
    if exhaustive and n <= MAX_EXHAUSTIVE_N:
        out["verifier_accepts"] = sum(accepts(game_data, grid) for grid in latin_squares(n))
    return out


def label(count, limit):
    if count == 0:
        return "unsolvable"
    if count == 1:
        return "unique"
    return f"{limit}+ solutions" if count >= limit else "multiple"


def audit_file(path, accepts, limit=1000, exhaustive=False):
    import pandas as pd

    df = pd.read_parquet(path)
    rows = df[df.data_source.isin(["futoshiki", "val/futoshiki"])]
    return [audit_row(json.loads(r.extra_info["game_data_str"]), accepts, limit, exhaustive) for r in rows.itertuples()]


def summarize(results, limit):
    lines = [f"{len(results)} Futoshiki rows"]
    by_setting = Counter((r["n"], r["inequalities"], r["givens"], label(r["solutions"], limit)) for r in results)
    for (n, ineq, giv, lab), k in sorted(by_setting.items()):
        lines.append(f"  {n}x{n}, {ineq} inequalities, {giv} givens: {lab}: {k}")
    unsolvable = sum(r["solutions"] == 0 for r in results)
    lines.append(f"  unsolvable: {unsolvable} / {len(results)}; stored answer accepted by SynLogic's verifier: "
                 f"{sum(r['stored_ok'] for r in results)} / {len(results)}")
    checked = [r for r in results if "verifier_accepts" in r]
    if checked:
        bad = [r for r in checked if r["verifier_accepts"] != min(r["solutions"], limit)]
        lines.append(f"  exhaustive check of {len(checked)} boards: SynLogic's verifier and our solver disagree on "
                     f"{len(bad)}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--limit", type=int, default=1000, help="stop counting solutions here")
    ap.add_argument("--exhaustive", action="store_true", help="also try every Latin square (boards up to 5x5)")
    args = ap.parse_args(argv)
    accepts = synlogic_verifier()
    status = 0
    for path in args.files:
        results = audit_file(path, accepts, args.limit, args.exhaustive)
        print(f"== {path}\n{summarize(results, args.limit)}")
        if any("verifier_accepts" in r and r["verifier_accepts"] != min(r["solutions"], args.limit) for r in results):
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
