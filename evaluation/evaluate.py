import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from train import CLASSES, macro_f1  # noqa: E402

RESULTS_DIR = ROOT / "training" / "results"
TRAIN_FILE = ROOT / "preprocessing" / "step3_splits" / "output" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "output"
TEST_PARTS = ["all", "perc", "mteb"]

# the 6 rows of table 3, other runs in training/results are ignored
CONFIGS = [
    "baseline_clean+extra_plain_tuned",
    "bilstm_clean+extra_plain_tuned",
    "bilstm_no_line_bias_clean+extra_plain_tuned",
    "bilstm_clean+extra_weighted_tuned",
    "bilstm_clean_plain_tuned",
    "bilstm_mean_clean+extra_plain_tuned",
]

COMPARISONS = [
    ("bilstm_no_line_bias_clean+extra_plain_tuned", "bilstm_clean+extra_plain_tuned"),
    ("bilstm_no_line_bias_clean+extra_plain_tuned", "baseline_clean+extra_plain_tuned"),
]
N_RESAMPLES = 2000


def load_runs():
    runs = []
    for path in sorted(RESULTS_DIR.glob("*_test_predictions.csv")):
        run_name = path.name.removesuffix("_test_predictions.csv")
        config, seed = run_name.rsplit("_seed", 1)
        if config not in CONFIGS:
            continue
        val_f1 = json.loads((RESULTS_DIR / f"{run_name}.json").read_text())[
            "val_macro_f1"
        ]
        runs.append(
            {
                "config": config,
                "seed": int(seed),
                "val_macro_f1": val_f1,
                "predictions": pd.read_csv(path),
            }
        )
    runs.sort(key=lambda run: (CONFIGS.index(run["config"]), run["seed"]))
    return runs


# a run that always predicts the most common training emotion
def majority_class_run(test_predictions):
    majority = pd.read_parquet(TRAIN_FILE)["label_id"].value_counts().idxmax()
    return {
        "config": "majority_class",
        "seed": 0,
        "val_macro_f1": np.nan,
        "predictions": test_predictions.assign(prediction=majority),
    }


def summary_table(runs):
    rows = []
    for run in runs:
        row = {"config": run["config"], "val_macro_f1": run["val_macro_f1"]}
        for part in TEST_PARTS:
            poems = run["predictions"]
            if part != "all":
                poems = poems[poems["source_group"] == part]
            row[f"test_{part}_macro_f1"] = macro_f1(
                poems["label_id"], poems["prediction"]
            )
            row[f"test_{part}_accuracy"] = accuracy_score(
                poems["label_id"], poems["prediction"]
            )
        rows.append(row)
    return pd.DataFrame(rows).groupby("config", sort=False).agg(["mean", "std"])


def per_class_table(runs):
    rows = []
    for run in runs:
        poems = run["predictions"]
        f1s = f1_score(
            poems["label_id"],
            poems["prediction"],
            average=None,
            labels=range(len(CLASSES)),
            zero_division=0,
        )
        rows += [
            {"config": run["config"], "emotion": emotion, "f1": f1}
            for emotion, f1 in zip(CLASSES, f1s)
        ]
    table = (
        pd.DataFrame(rows)
        .groupby(["config", "emotion"], sort=False)["f1"]
        .agg(["mean", "std"])
    )
    return table.reset_index()


def plot_per_class(table, test_counts, path):
    configs = table["config"].unique()
    width = 0.8 / len(configs)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, config in enumerate(configs):
        rows = table[table["config"] == config]
        ax.bar(
            np.arange(len(CLASSES)) + i * width,
            rows["mean"],
            width,
            yerr=rows["std"].fillna(0),
            capsize=2,
            label=config,
        )
    labels = [
        f"{emotion}\n({test_counts.get(i, 0)} poems)"
        for i, emotion in enumerate(CLASSES)
    ]
    ax.set_xticks(
        np.arange(len(CLASSES)) + width * (len(configs) - 1) / 2, labels, fontsize=8
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test F1 (mean over seeds)")
    ax.legend(
        fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(counts, config, path):
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            colour = "white" if shares[row, column] > 0.5 else "black"
            ax.text(
                column,
                row,
                counts[row, column],
                ha="center",
                va="center",
                color=colour,
                fontsize=9,
            )
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title(f"{config} (summed over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bootstrap_difference(runs_a, runs_b):
    labels = runs_a[0]["predictions"]["label_id"].to_numpy()
    predictions_a = [run["predictions"]["prediction"].to_numpy() for run in runs_a]
    predictions_b = [run["predictions"]["prediction"].to_numpy() for run in runs_b]

    # resample the test poems and score both models on the same sample each time
    rng = np.random.default_rng(0)
    differences = []
    for _ in range(N_RESAMPLES):
        sample = rng.integers(0, len(labels), len(labels))
        f1_a = np.mean([macro_f1(labels[sample], p[sample]) for p in predictions_a])
        f1_b = np.mean([macro_f1(labels[sample], p[sample]) for p in predictions_b])
        differences.append(f1_a - f1_b)
    return np.percentile(differences, [2.5, 97.5])


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit(
            f"No *_test_predictions.csv in {RESULTS_DIR}: run training/train.py first"
        )
    test_poems = runs[0]["predictions"]
    assert all(
        run["predictions"]["poem_id"].equals(test_poems["poem_id"]) for run in runs
    )
    runs.append(majority_class_run(test_poems))
    OUTPUT_DIR.mkdir(exist_ok=True)

    summary = summary_table(runs)
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    print("Macro-F1 (mean over seeds):")
    print(summary.xs("mean", axis=1, level=1).round(3).to_string())

    per_class = per_class_table(runs)
    per_class.to_csv(OUTPUT_DIR / "per_class_f1.csv", index=False)
    plot_per_class(
        per_class,
        test_poems["label_id"].value_counts(),
        OUTPUT_DIR / "per_class_f1.png",
    )

    configs = list(dict.fromkeys(run["config"] for run in runs))
    for config in configs:
        counts = sum(
            confusion_matrix(
                run["predictions"]["label_id"],
                run["predictions"]["prediction"],
                labels=range(len(CLASSES)),
            )
            for run in runs
            if run["config"] == config
        )
        pd.DataFrame(counts, index=CLASSES, columns=CLASSES).to_csv(
            OUTPUT_DIR / f"confusion_{config}.csv"
        )
        plot_confusion(counts, config, OUTPUT_DIR / f"confusion_{config}.png")

    rows = []
    for config_a, config_b in COMPARISONS:
        if config_a in configs and config_b in configs:
            low, high = bootstrap_difference(
                [r for r in runs if r["config"] == config_a],
                [r for r in runs if r["config"] == config_b],
            )
            rows.append(
                {
                    "model_a": config_a,
                    "model_b": config_b,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
            print(f"{config_a} - {config_b}: 95% interval [{low:.3f}, {high:.3f}]")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "bootstrap.csv", index=False)

    print(
        f"Wrote summary, per-class F1, confusion matrices and bootstrap to {OUTPUT_DIR.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
