import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from text_pipeline import pad_batch  # noqa: E402
from train import CLASSES, load_checkpoint  # noqa: E402

CHECKPOINT = (
    ROOT / "training" / "checkpoints" / "bilstm_clean+extra_plain_tuned_seed42.pt"
)
TEST_FILE = ROOT / "preprocessing" / "step3_splits" / "output" / "test.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "output" / "heatmaps"
N_POEMS = 6
MAX_LINES = 12
MAX_WORDS = 80


def predict_one(model, pipeline, text):
    word_ids, line_ids = pipeline.encode(text)
    batch = pad_batch([(word_ids, line_ids, 0)])
    with torch.no_grad():
        scores = model(batch["word_ids"], batch["line_ids"], batch["lengths"])
    weights = model.last_attention[0]
    words = [
        (word, line, weights[i].item())
        for i, (word, line) in enumerate(pipeline.words(text))
    ]
    return scores.argmax(dim=1).item(), words


def plot_heatmap(words, title, path):
    n_lines = words[-1][1] + 1
    n_columns = max(Counter(line for _, line, _ in words).values())
    darkest = max(weight for _, _, weight in words)
    grid = np.full((n_lines, n_columns), np.nan)

    fig, ax = plt.subplots(figsize=(1.3 * n_columns + 1, 0.45 * n_lines + 1.2))
    next_column = [0] * n_lines
    for word, line, weight in words:
        column = next_column[line]
        grid[line, column] = weight
        colour = "white" if weight > 0.6 * darkest else "black"
        ax.text(column, line, word, ha="center", va="center", fontsize=8, color=colour)
        next_column[line] += 1

    ax.imshow(grid, cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks([])
    ax.set_yticks(range(n_lines), [f"line {i + 1}" for i in range(n_lines)], fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    model, pipeline = load_checkpoint(CHECKPOINT)
    test = pd.read_parquet(TEST_FILE)
    short = test[(test["n_lines"] <= MAX_LINES) & (test["n_words"] <= MAX_WORDS)]
    poems = short.sample(N_POEMS, random_state=42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for poem_id, text, label in zip(poems["poem_id"], poems["text"], poems["label_id"]):
        predicted, words = predict_one(model, pipeline, text)
        title = f"{poem_id}: true {CLASSES[label]}, predicted {CLASSES[predicted]}"
        plot_heatmap(words, title, OUTPUT_DIR / f"heatmap_{poem_id}.png")
        rows += [
            {"poem_id": poem_id, "line": line + 1, "word": word, "weight": weight}
            for word, line, weight in words
        ]
        print(title)

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "attention_weights.csv", index=False)
    print(f"Wrote {len(poems)} heatmaps to {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
