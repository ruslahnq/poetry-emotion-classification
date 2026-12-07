import argparse
import itertools
import json

import pandas as pd
import torch
from torch import nn

from glove import load_glove
from text_pipeline import TextPipeline, build_vocab
from train import GLOVE_FILE, ROOT, build_model, fit, load_poems, make_batches, set_seed

SEED = 42
GRIDS = {
    "baseline": {
        "lr": [3e-3, 1e-3, 3e-4],
        "dropout": [0.3, 0.5],
        "hidden_size": [64, 128, 256],
        "weight_decay": [0.0, 1e-4],
    },
    "bilstm": {
        "lr": [1e-3, 3e-3, 3e-4],
        "dropout": [0.3, 0.5],
        "hidden_size": [128, 64],
        "weight_decay": [0.0, 1e-4],
    },
}
HPARAMS_DIR = ROOT / "training" / "hparams"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(GRIDS))
    parser.add_argument(
        "--glove", default=str(GLOVE_FILE), help="path to glove.6B.300d.txt"
    )
    args = parser.parse_args()
    grid = GRIDS[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    combinations = [
        dict(zip(grid, values)) for values in itertools.product(*grid.values())
    ]

    train, val, _ = load_poems(clean_only=False)
    pipeline = TextPipeline(build_vocab(train["text"]))
    val_batches = make_batches(val, pipeline, shuffle=False, seed=SEED)
    glove_matrix, _ = load_glove(args.glove, pipeline.vocab)

    rows = []
    for i, hparams in enumerate(combinations, start=1):
        print(f"\n[{i}/{len(combinations)}] {args.model} {hparams}")
        # same seed and batch order for every setting
        set_seed(SEED)
        train_batches = make_batches(train, pipeline, shuffle=True, seed=SEED)
        model = build_model(args.model, glove_matrix, hparams).to(device)
        best_f1, best_epoch = fit(
            model,
            train_batches,
            val_batches,
            val["label_id"],
            nn.CrossEntropyLoss(),
            hparams,
            device,
        )
        rows.append({**hparams, "val_macro_f1": best_f1, "best_epoch": best_epoch})

    results = pd.DataFrame(rows)
    # on a tie, the first setting in the grid wins
    best = combinations[results["val_macro_f1"].idxmax()]

    HPARAMS_DIR.mkdir(exist_ok=True)
    results.sort_values("val_macro_f1", ascending=False, kind="stable").to_csv(
        HPARAMS_DIR / f"{args.model}_grid.csv", index=False
    )
    (HPARAMS_DIR / f"{args.model}.json").write_text(json.dumps(best, indent=2))
    print(
        f"\nBest for {args.model}: {best} (val macro-F1 {results['val_macro_f1'].max():.3f})"
    )


if __name__ == "__main__":
    main()
