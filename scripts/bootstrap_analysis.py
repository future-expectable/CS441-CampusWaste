"""Paired cluster bootstrap analysis (item-group level, B=10,000) for CampusWaste test predictions."""

import argparse
import csv
import json
import random
from collections import defaultdict

CLASSES = ["Compost", "Landfill", "Recycle"]


def macro_f1(y_true, y_pred):
    """Compute unweighted 3-class Macro F1 score."""
    f1s = []
    for cls in CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(CLASSES)


def accuracy(y_true, y_pred):
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def percentile_ci(values, alpha=0.05):
    vals = sorted(values)
    n = len(vals)
    lo = vals[int((alpha / 2) * n)]
    hi = vals[int((1 - alpha / 2) * n) - 1]
    return lo, hi


def run_bootstrap(pred_csv, n_boot=10000, seed=441, out_json=None):
    clusters = defaultdict(list)
    all_rows = []
    with open(pred_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["pred_majority"] = "Landfill"
            clusters[int(row["item_id"])].append(row)
            all_rows.append(row)

    item_ids = sorted(clusters.keys())
    n_clusters = len(item_ids)
    print(f"Loaded {len(all_rows)} test images grouped into {n_clusters} independent item clusters.")

    # Point estimates on full test set
    y_true_full = [r["true_label"] for r in all_rows]
    model_keys = {
        "majority": "pred_majority",
        "baseline": "pred_baseline",
        "v1": "pred_v1",
        "v2": "pred_v2",
    }
    point_f1 = {}
    point_acc = {}
    for name, col in model_keys.items():
        y_pred_full = [r[col] for r in all_rows]
        point_f1[name] = macro_f1(y_true_full, y_pred_full)
        point_acc[name] = accuracy(y_true_full, y_pred_full)

    # Pre-extract per-cluster label tuples for fast bootstrap
    cluster_data = {}
    for cid in item_ids:
        rows = clusters[cid]
        cluster_data[cid] = {
            "true": [r["true_label"] for r in rows],
            "majority": [r["pred_majority"] for r in rows],
            "baseline": [r["pred_baseline"] for r in rows],
            "v1": [r["pred_v1"] for r in rows],
            "v2": [r["pred_v2"] for r in rows],
        }

    rng = random.Random(seed)
    boot_f1 = {k: [] for k in model_keys}
    boot_diff = {
        "v1_minus_baseline": [],
        "v2_minus_v1": [],
        "v2_minus_baseline": [],
        "baseline_minus_majority": [],
        "v1_minus_majority": [],
        "v2_minus_majority": [],
    }

    for _ in range(n_boot):
        sampled_ids = [item_ids[rng.randrange(n_clusters)] for _ in range(n_clusters)]
        yt = []
        yp = {k: [] for k in model_keys}
        for cid in sampled_ids:
            cd = cluster_data[cid]
            yt.extend(cd["true"])
            for k in model_keys:
                yp[k].extend(cd[k])

        f1_iter = {k: macro_f1(yt, yp[k]) for k in model_keys}
        for k in model_keys:
            boot_f1[k].append(f1_iter[k])

        boot_diff["v1_minus_baseline"].append(f1_iter["v1"] - f1_iter["baseline"])
        boot_diff["v2_minus_v1"].append(f1_iter["v2"] - f1_iter["v1"])
        boot_diff["v2_minus_baseline"].append(f1_iter["v2"] - f1_iter["baseline"])
        boot_diff["baseline_minus_majority"].append(f1_iter["baseline"] - f1_iter["majority"])
        boot_diff["v1_minus_majority"].append(f1_iter["v1"] - f1_iter["majority"])
        boot_diff["v2_minus_majority"].append(f1_iter["v2"] - f1_iter["majority"])

    results = {
        "n_images": len(all_rows),
        "n_clusters": n_clusters,
        "n_bootstrap": n_boot,
        "seed": seed,
        "models": {},
        "paired_differences": {},
    }

    print(f"\n=== Paired Cluster Bootstrap Results (B={n_boot}, seed={seed}, {n_clusters} item clusters) ===")
    for k in ("majority", "baseline", "v1", "v2"):
        lo, hi = percentile_ci(boot_f1[k])
        results["models"][k] = {
            "macro_f1": round(point_f1[k], 4),
            "ci_95": [round(lo, 4), round(hi, 4)],
            "accuracy": round(point_acc[k], 4),
        }
        print(f"  {k:10s}: Macro F1 = {point_f1[k]:.4f}  (95% CI: [{lo:.4f}, {hi:.4f}]) | Acc = {point_acc[k]*100:.2f}%")

    print("\n=== Paired Macro-F1 Differences (95% CI) ===")
    pair_specs = [
        ("v1_minus_baseline", "v1", "baseline"),
        ("v2_minus_v1", "v2", "v1"),
        ("v2_minus_baseline", "v2", "baseline"),
        ("baseline_minus_majority", "baseline", "majority"),
        ("v1_minus_majority", "v1", "majority"),
        ("v2_minus_majority", "v2", "majority"),
    ]
    for key, a, b in pair_specs:
        diff_pt = point_f1[a] - point_f1[b]
        lo, hi = percentile_ci(boot_diff[key])
        crosses_zero = (lo <= 0.0 <= hi)
        results["paired_differences"][key] = {
            "diff": round(diff_pt, 4),
            "ci_95": [round(lo, 4), round(hi, 4)],
            "crosses_zero": crosses_zero,
        }
        sig = "crosses 0 (not statistically significant)" if crosses_zero else "excludes 0"
        print(f"  {key:24s}: {diff_pt:+.4f}  (95% CI: [{lo:+.4f}, {hi:+.4f}]) -> {sig}")

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved bootstrap summary to {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired cluster bootstrap on UIUC test predictions.")
    parser.add_argument("--preds", default="predictions/test_predictions.csv", help="Path to test_predictions.csv")
    parser.add_argument("--n-boot", type=int, default=10000, help="Number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=441, help="Random seed")
    parser.add_argument("--out", default="predictions/bootstrap_results.json", help="Output JSON summary path")
    args = parser.parse_args()
    run_bootstrap(args.preds, args.n_boot, args.seed, args.out)
