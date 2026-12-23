#!/usr/bin/env python3
"""
compare_csv.py - compare two CSV files and say whether (and where) they differ.

Examples
  # same table? (row by row, in order)
  python compare_csv.py a.csv b.csv

  # best.pt vs best.onnx predictions: match rows by frame number, ignore tiny confidence differences
  python compare_csv.py model_test/pt/j_predictions.csv model_test/onnx/j_predictions.csv --key frame_idx --tol 0.02

  # two events files (lines starting with # are ignored), save every difference to a CSV
  python compare_csv.py v1_auto_events.csv v2_auto_events.csv --tol 0.1 --out diff.csv

Options
  --key COLS        column(s) that identify a row (comma separated). Without it rows are compared by position.
  --tol X           numbers closer than X count as equal (default 0 = exact).
  --ignore COLS     columns to leave out of the comparison.
  --max-show N      how many differences to print (default 20).
  --out FILE        write ALL differences to this CSV.
Exit code: 0 = identical, 1 = different, 2 = could not read.
"""
import argparse
import csv
import sys


def load(path):
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in csv.reader(l for l in fh if l.strip() and not l.lstrip().startswith("#"))]
    except OSError as ex:
        print(f"Cannot read {path}: {ex}")
        sys.exit(2)
    if not rows:
        print(f"{path} is empty")
        sys.exit(2)
    head = [h.strip() for h in rows[0]]
    return head, rows[1:]


def same(a, b, tol):
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description="Compare two CSV files")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--key", default="")
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--ignore", default="")
    ap.add_argument("--max-show", type=int, default=20)
    ap.add_argument("--out")
    P = ap.parse_args()

    ha, ra = load(P.a)
    hb, rb = load(P.b)
    ignore = {c.strip() for c in P.ignore.split(",") if c.strip()}
    diffs = []  # (where, column, value_a, value_b)

    only_a = [c for c in ha if c not in hb]
    only_b = [c for c in hb if c not in ha]
    if only_a or only_b:
        print(f"Columns only in A: {only_a or '-'}   only in B: {only_b or '-'}")
    if ha != hb and not (only_a or only_b):
        print("Same columns but in a different order (compared by name).")
    cols = [c for c in ha if c in hb and c not in ignore]
    ia, ib = {c: ha.index(c) for c in cols}, {c: hb.index(c) for c in cols}
    keys = [k.strip() for k in P.key.split(",") if k.strip()]
    for k in keys:
        if k not in cols:
            print(f"Key column '{k}' must exist in both files. Common columns: {cols}")
            sys.exit(2)

    def cell(row, idx):
        return row[idx] if idx < len(row) else ""

    if keys:
        def index(rows, ix):
            d = {}
            for r in rows:
                d.setdefault(tuple(cell(r, ix[k]) for k in keys), r)
            return d
        da, db = index(ra, ia), index(rb, ib)
        for k in da:
            if k not in db:
                diffs.append((f"key {k}", "(row)", "present", "MISSING in B"))
        for k in db:
            if k not in da:
                diffs.append((f"key {k}", "(row)", "MISSING in A", "present"))
        for k in da:
            if k in db:
                for c in cols:
                    if c in keys:
                        continue
                    va, vb = cell(da[k], ia[c]), cell(db[k], ib[c])
                    if not same(va, vb, P.tol):
                        diffs.append((f"key {k}", c, va, vb))
    else:
        if len(ra) != len(rb):
            diffs.append(("row count", "(rows)", str(len(ra)), str(len(rb))))
        for i in range(min(len(ra), len(rb))):
            for c in cols:
                va, vb = cell(ra[i], ia[c]), cell(rb[i], ib[c])
                if not same(va, vb, P.tol):
                    diffs.append((f"row {i + 1}", c, va, vb))

    print(f"A: {P.a}  ({len(ra)} rows)\nB: {P.b}  ({len(rb)} rows)")
    print(f"Compared {len(cols) - len(keys)} columns" + (f" by key {keys}" if keys else " by row position")
          + (f", tolerance {P.tol}" if P.tol else ", exact") + (f", ignoring {sorted(ignore)}" if ignore else ""))
    if not diffs and not only_a and not only_b:
        print("\nRESULT: IDENTICAL")
        sys.exit(0)
    if diffs:
        by_col = {}
        for _, c, _, _ in diffs:
            by_col[c] = by_col.get(c, 0) + 1
        print(f"\nRESULT: DIFFERENT - {len(diffs)} differences  (per column: {by_col})")
        print(f"\nFirst {min(P.max_show, len(diffs))}:")
        for w, c, va, vb in diffs[:P.max_show]:
            print(f"  {w:<28s} {c:<14s} A={va!r}  B={vb!r}")
        if P.out:
            with open(P.out, "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["where", "column", "value_A", "value_B"])
                wr.writerows(diffs)
            print(f"\nAll differences saved to {P.out}")
    else:
        print("\nRESULT: DIFFERENT - only the column sets differ (values of common columns match)")
    sys.exit(1)


if __name__ == "__main__":
    main()
