from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "preprocessing" / "step2_cleaning" / "output"
OUTPUT_DIR = Path(__file__).parent / "output"

SEED = 42
MIN_GROUP = 7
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
SOURCE_GROUP = {"perc": "perc", "mteb_gew": "mteb", "mteb_emotion": "mteb"}


# groups like "love|perc", so every split gets the same mix of emotions and sources.
# classes with a too small group (hate) are grouped by emotion only
def strata(df):
    sizes = df.groupby(["label", "source_group"]).size()
    small_classes = set(sizes[sizes < MIN_GROUP].index.get_level_values("label"))
    return pd.Series(
        [
            label if label in small_classes else f"{label}|{source}"
            for label, source in zip(df["label"], df["source_group"])
        ],
        index=df.index,
    )


def main():
    clean = pd.read_parquet(INPUT_DIR / "clean.parquet")
    extra = pd.read_parquet(INPUT_DIR / "train_extra.parquet")
    clean["source_group"] = clean["source"].map(SOURCE_GROUP)
    extra["source_group"] = extra["source"].map(SOURCE_GROUP)

    groups = strata(clean)
    # 70% train, the other 30% is cut in half for val and test
    train, rest = train_test_split(
        clean, test_size=0.30, stratify=groups, random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=groups[rest.index], random_state=SEED
    )

    # extra poems only go to train, val and test stay clean
    train = pd.concat([train, extra])
    splits = {"train": train, "val": val, "test": test}

    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, split in splits.items():
        split.assign(split=name).sort_values("poem_id").to_parquet(
            OUTPUT_DIR / f"{name}.parquet", index=False
        )

    everything = pd.concat([split.assign(split=name) for name, split in splits.items()])
    everything["part"] = everything["split"] + " " + everything["source_group"]
    table = pd.crosstab(everything["label"], everything["part"]).reindex(CLASSES)
    table = table[[f"{name} {group}" for name in splits for group in ("perc", "mteb")]]
    table.loc["total"] = table.sum()
    table.to_csv(OUTPUT_DIR / "split_counts.csv")

    print(
        f"train {len(train)} (clean {len(train) - len(extra)} + extra {len(extra)}), "
        f"val {len(val)}, test {len(test)}"
    )
    print(table.to_string())


if __name__ == "__main__":
    main()
