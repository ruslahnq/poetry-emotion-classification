import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "dataset_analysis" / "data" / "english_combined.parquet"
OUTPUT_DIR = Path(__file__).parent / "output"

# our 9 classes, the position in this list is the label_id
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


def main():
    df = pd.read_parquet(INPUT)

    our_emotions = df["label_names"].map(
        lambda names: [n for n in names if n in CLASSES]
    )

    df["label"] = our_emotions.map(lambda names: names[0] if names else None)
    # clean: the main emotion is one of ours
    # extra: only a weaker emotion is, these poems are used for training only
    df["quality"] = df["label_name"].isin(CLASSES).map({True: "clean", False: "extra"})

    removed = df[df["label"].isna()]
    kept = df[df["label"].notna()].copy()
    kept["label_names"] = our_emotions[kept.index]
    kept["label_id"] = kept["label"].map(CLASSES.index)
    clean = kept[kept["quality"] == "clean"]
    extra = kept[kept["quality"] == "extra"]

    OUTPUT_DIR.mkdir(exist_ok=True)
    clean.to_parquet(OUTPUT_DIR / "clean.parquet", index=False)
    extra.to_parquet(OUTPUT_DIR / "train_extra.parquet", index=False)
    removed = removed.assign(
        label_names=removed["label_names"].map(lambda names: json.dumps(list(names)))
    )
    removed[["poem", "label_name", "label_names"]].to_csv(
        OUTPUT_DIR / "removed.csv", index=False
    )

    print(
        f"{len(df)} poems -> clean {len(clean)}, train_extra {len(extra)}, removed {len(removed)}"
    )


if __name__ == "__main__":
    main()
