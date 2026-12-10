"""Compute inter-annotator agreement, contingency table, and Cohen's kappa from dual_annotations.csv."""

import csv
from collections import Counter

LABELS = ["R", "C", "L"]


def main(csv_path="annotations/dual_annotations.csv"):
    pairs = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pairs.append((row["annotator_1_jiaxuan"].strip(), row["annotator_2_jiayang"].strip()))

    n = len(pairs)
    counts = Counter(pairs)
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n

    p1 = {lbl: sum(1 for a, _ in pairs if a == lbl) / n for lbl in LABELS}
    p2 = {lbl: sum(1 for _, b in pairs if b == lbl) / n for lbl in LABELS}
    pe = sum(p1[lbl] * p2[lbl] for lbl in LABELS)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

    print(f"Total items evaluated: {n}")
    print(f"Exact agreement: {agree}/{n} ({po * 100:.2f}%)")
    print(f"Expected chance agreement (p_e): {pe:.4f}")
    print(f"Cohen's kappa: {kappa:.4f}\n")

    print("Contingency Table (Rows = Annotator 1, Cols = Annotator 2):")
    header = "       " + "  ".join(f"{lbl:>5s}" for lbl in LABELS)
    print(header)
    for r in LABELS:
        vals = "  ".join(f"{counts[(r, c)]:5d}" for c in LABELS)
        print(f"  {r:>3s}: {vals}")


if __name__ == "__main__":
    main()
