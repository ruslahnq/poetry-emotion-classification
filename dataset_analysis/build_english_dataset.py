import json
import re
from pathlib import Path

import pandas as pd

HF = "https://huggingface.co/datasets/PoetryMTEB/{}/resolve/refs%2Fconvert%2Fparquet/{}/0000.parquet"
DATA_DIR = Path(__file__).parent / "data"
PERC_PATH = DATA_DIR / "PERC_mendelly.xlsx"

MERGED_LABELS = {
    "Pride": "Pride/Courage",
    "Contentment": "Contentment/Peace",
    "Interest": "Interest/Surprise",
}
PERC_TO_LABEL = {
    "love": "Love",
    "sad": "Sadness",
    "joy": "Joy",
    "anger": "Anger",
    "fear": "Fear",
    "hate": "Hate",
    "courage": "Pride/Courage",
    "peace": "Contentment/Peace",
    "surprise": "Interest/Surprise",
}
# if a poem is in several datasets, we keep the copy with the most reliable label
SOURCE_PRIORITY = [
    "mteb_gew gold",
    "mteb_gew silver",
    "perc",
    "mteb_gew train",
    "mteb_emotion",
]
COLUMNS = ["source", "source_split", "poem_id", "poem", "label_name", "label_names"]


def load_gew():
    parts = {"gold": "gold/test", "silver": "silver/test", "train": "train/train"}
    frames = []
    for split, path in parts.items():
        df = pd.read_parquet(
            HF.format("MultilingualPoetryGEWEmotionClassification", path)
        )
        frames.append(
            df[df["language"] == "ENG"].assign(source="mteb_gew", source_split=split)
        )
    df = pd.concat(frames, ignore_index=True)
    df["label_names"] = df["label_names"].map(list)
    return df


def load_emotion():
    frames = []
    for split in ["train", "validation", "test"]:
        df = pd.read_parquet(
            HF.format("MultilingualPoetryEmotionClassification", f"default/{split}")
        )
        frames.append(
            df[df["language"] == "ENG"].assign(
                source="mteb_emotion", source_split=split
            )
        )
    df = pd.concat(frames, ignore_index=True)

    # sort the emotions by centrality, the strongest one is the main emotion
    names = []
    for text in df["emotions"]:
        emotions = sorted(json.loads(text), key=lambda e: e["centrality"], reverse=True)
        names.append([e["family"] for e in emotions])
    df["label_names"] = names
    df["label_name"] = df["label_names"].str[0]
    return df.rename(columns={"content": "poem"})


def load_perc():
    df = pd.read_excel(PERC_PATH).rename(columns={"Poem": "poem"})
    df["label_name"] = df["Emotion"].str.strip().map(PERC_TO_LABEL)
    df["label_names"] = df["label_name"].map(lambda name: [name])
    df["poem_id"] = [f"PERC-{i:04d}" for i in range(1, len(df) + 1)]
    return df.assign(source="perc", source_split=None)


def priority(source, split):
    name = f"mteb_gew {split}" if source == "mteb_gew" else source
    return SOURCE_PRIORITY.index(name)


def main():
    df = pd.concat([load_gew(), load_emotion(), load_perc()], ignore_index=True)[
        COLUMNS
    ]
    df["poem"] = df["poem"].str.strip()

    df["label_name"] = df["label_name"].replace(MERGED_LABELS)
    df["label_names"] = df["label_names"].map(
        lambda names: [MERGED_LABELS.get(n, n) for n in names]
    )

    # most reliable copies go first, because drop_duplicates keeps the first one
    df["_priority"] = [
        priority(source, split)
        for source, split in zip(df["source"], df["source_split"])
    ]
    df = df.sort_values("_priority", kind="stable")
    df["_letters"] = df["poem"].map(lambda text: re.sub(r"[^a-z]", "", text.lower()))

    # a few perc poems appear twice with different labels, we drop every copy of those
    perc = df[df["source"] == "perc"]
    labels_per_poem = perc.groupby("_letters")["label_name"].nunique()
    conflicting = df["_letters"].isin(labels_per_poem[labels_per_poem > 1].index)
    df = df[~conflicting]

    combined = (
        df.drop_duplicates("_letters")
        .drop(columns=["_priority", "_letters"])
        .reset_index(drop=True)
    )

    DATA_DIR.mkdir(exist_ok=True)
    combined.to_parquet(DATA_DIR / "english_combined.parquet", index=False)
    print(
        f"{conflicting.sum()} PERC poems with conflicting labels dropped; "
        f"{len(df)} rows -> {len(combined)} unique poems"
    )
    print(combined.groupby(["source", "source_split"], dropna=False).size().to_string())


if __name__ == "__main__":
    main()
