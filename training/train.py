import argparse
import copy
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from baseline_mlp import AveragedGloveMLP
from bilstm_attention import BiLSTMAttention
from glove import GLOVE_DIM, load_glove
from text_pipeline import TextPipeline, build_vocab, pad_batch

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 5
MAX_GRAD_NORM = 5.0

CLASSES = [
    "Love",
    "Sadness",
    "Joy",
    "Anger",
    "Fear",
    "Hate",
    "Pride/Courage",
    "Contentment/Peace",
    "Interest/Surprise",
]
MODELS = {
    "baseline": AveragedGloveMLP,
    "bilstm": BiLSTMAttention,
    # ablations: no line bias, and no attention at all (the states are just averaged)
    "bilstm_no_line_bias": partial(BiLSTMAttention, line_bias=False),
    "bilstm_mean": partial(BiLSTMAttention, attention=False, line_bias=False),
}

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "preprocessing" / "step3_splits" / "output"
GLOVE_FILE = ROOT / "glove.6B.300d.txt"
CHECKPOINT_DIR = ROOT / "training" / "checkpoints"
RESULTS_DIR = ROOT / "training" / "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_poems(clean_only):
    train, val, test = [
        pd.read_parquet(SPLITS_DIR / f"{split}.parquet")
        for split in ("train", "val", "test")
    ]
    if clean_only:
        train = train[train["quality"] == "clean"]
    return train, val, test


def make_batches(poems, pipeline, shuffle, seed):
    examples = [
        (*pipeline.encode(text), label)
        for text, label in zip(poems["text"], poems["label_id"])
    ]
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        examples,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=pad_batch,
        generator=generator,
    )


# eq. 3: rare emotions get bigger weights
def class_weights(labels):
    counts = np.bincount(labels, minlength=len(CLASSES))
    return torch.tensor(len(labels) / (len(CLASSES) * counts), dtype=torch.float)


def build_model(model_name, glove_matrix, hparams):
    model_hparams = {
        name: value
        for name, value in hparams.items()
        if name not in ("lr", "weight_decay")
    }
    return MODELS[model_name](glove_matrix, **model_hparams)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    pipeline = TextPipeline(checkpoint["vocab"])
    empty_matrix = torch.zeros(len(checkpoint["vocab"]), GLOVE_DIM)
    model = build_model(checkpoint["model_name"], empty_matrix, checkpoint["hparams"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, pipeline


def get_scores(model, batch, device):
    batch = {name: tensor.to(device) for name, tensor in batch.items()}
    return (
        model(batch["word_ids"], batch["line_ids"], batch["lengths"]),
        batch["labels"],
    )


def train_one_epoch(model, train_batches, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in train_batches:
        scores, labels = get_scores(model, batch, device)
        loss = loss_fn(scores, labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(train_batches.dataset)


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    predictions = []
    for batch in batches:
        scores, _ = get_scores(model, batch, device)
        predictions += scores.argmax(dim=1).tolist()
    return np.array(predictions)


def macro_f1(labels, predictions):
    return f1_score(
        labels,
        predictions,
        average="macro",
        labels=range(len(CLASSES)),
        zero_division=0,
    )


def fit(model, train_batches, val_batches, val_labels, loss_fn, hparams, device):
    # glove is frozen, so adam only gets the other weights
    trainable = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.Adam(
        trainable,
        lr=hparams.get("lr", LEARNING_RATE),
        weight_decay=hparams.get("weight_decay", WEIGHT_DECAY),
    )
    print(f"trainable weights: {sum(weight.numel() for weight in trainable):,}")

    best_f1, best_epoch, best_weights = -1.0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_batches, loss_fn, optimizer, device)
        val_f1 = macro_f1(val_labels, predict(model, val_batches, device))
        print(
            f"epoch {epoch:>2}  train loss {train_loss:.3f}  val macro-F1 {val_f1:.3f}"
        )

        # keep the best val epoch, stop after 5 epochs without improvement
        if val_f1 > best_f1:
            best_f1, best_epoch, best_weights = (
                val_f1,
                epoch,
                copy.deepcopy(model.state_dict()),
            )
        elif epoch - best_epoch >= PATIENCE:
            print(f"Early stopping: no val improvement for {PATIENCE} epochs")
            break

    model.load_state_dict(best_weights)
    return best_f1, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="ablation: train without the extra poems",
    )
    parser.add_argument(
        "--class-weights", action="store_true", help="ablation: class-weighted loss"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--glove", default=str(GLOVE_FILE), help="path to glove.6B.300d.txt"
    )
    parser.add_argument(
        "--hparams", help="JSON file with the tuned values (from tune.py)"
    )
    args = parser.parse_args()

    hparams = json.loads(Path(args.hparams).read_text()) if args.hparams else {}
    # evaluate.py reads this run name format
    data = "clean" if args.clean_only else "clean+extra"
    loss_type = "weighted" if args.class_weights else "plain"
    tuned = "_tuned" if hparams else ""
    run = f"{args.model}_{data}_{loss_type}{tuned}_seed{args.seed}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run {run} on {device}, hparams {hparams}")

    train, val, test = load_poems(args.clean_only)
    pipeline = TextPipeline(build_vocab(train["text"]))
    train_batches = make_batches(train, pipeline, shuffle=True, seed=args.seed)
    val_batches = make_batches(val, pipeline, shuffle=False, seed=args.seed)
    test_batches = make_batches(test, pipeline, shuffle=False, seed=args.seed)
    print(
        f"train {len(train)}, val {len(val)}, test {len(test)} poems; vocabulary {len(pipeline.vocab)} words"
    )

    glove_matrix, glove_coverage = load_glove(args.glove, pipeline.vocab)
    model = build_model(args.model, glove_matrix, hparams).to(device)
    weights = (
        class_weights(train["label_id"]).to(device) if args.class_weights else None
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_f1, best_epoch = fit(
        model, train_batches, val_batches, val["label_id"], loss_fn, hparams, device
    )
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_name": args.model,
            "vocab": pipeline.vocab,
            "hparams": hparams,
            "epoch": best_epoch,
        },
        CHECKPOINT_DIR / f"{run}.pt",
    )

    test["prediction"] = predict(model, test_batches, device)
    results = {
        "run": run,
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "glove_coverage": glove_coverage,
    }
    print(f"\nBest epoch {best_epoch} (val macro-F1 {best_f1:.3f})")
    for part, poems in [
        ("test_all", test),
        ("test_perc", test[test["source_group"] == "perc"]),
        ("test_mteb", test[test["source_group"] == "mteb"]),
    ]:
        results[part] = {
            "macro_f1": macro_f1(poems["label_id"], poems["prediction"]),
            "accuracy": accuracy_score(poems["label_id"], poems["prediction"]),
        }
        print(
            f"{part:<10} macro-F1 {results[part]['macro_f1']:.3f}  accuracy {results[part]['accuracy']:.3f}"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{run}.json").write_text(json.dumps(results, indent=2))
    test[["poem_id", "source_group", "label_id", "prediction"]].to_csv(
        RESULTS_DIR / f"{run}_test_predictions.csv", index=False
    )
    print(f"Saved {run}.pt, {run}.json and {run}_test_predictions.csv")


if __name__ == "__main__":
    main()
