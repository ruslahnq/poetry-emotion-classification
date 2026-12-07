import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "preprocessing" / "step1_labels" / "output"
OUTPUT_DIR = Path(__file__).parent / "output"
FILES = ["clean", "train_extra"]

QUOTES = str.maketrans({"‘": "'", "’": "'", "‛": "'", "“": '"', "”": '"', "„": '"'})
MAX_TITLE_WORDS = 20
# same order as in build_english_dataset.py
SOURCE_PRIORITY = [
    "mteb_gew gold",
    "mteb_gew silver",
    "perc",
    "mteb_gew train",
    "mteb_emotion",
]


def fix_unicode(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("​", "").replace("﻿", "")
    text = text.translate(QUOTES)
    return re.sub(r"[ \t]*(?:—|–|-{2,})[ \t]*", " - ", text)


def remove_urls(text):
    lines = [
        line
        for line in text.split("\n")
        if not re.search(r"See more at:\s*https?://", line)
    ]
    text = re.sub(r"https?://\S+|www\.\S+", "", "\n".join(lines))
    return text.replace("</>", "")


def fix_spaces(text):
    return "\n".join(re.sub(r" {2,}", " ", line.strip()) for line in text.split("\n"))


def remove_title(text):
    lines = text.split("\n")
    non_empty = [i for i, line in enumerate(lines) if line]
    if len(non_empty) < 2 or len(lines[non_empty[0]].split()) > MAX_TITLE_WORDS:
        return text
    return "\n".join(lines[non_empty[0] + 1 :])


# credit lines look like "by some author": lowercase "by" and 6 words at most
def remove_header_credits(text):
    def is_credit(line):
        return (
            (line.startswith("by ") and len(line.split()) <= 6)
            or line.startswith("English version by")
            or line.startswith("Original Language")
        )

    lines = text.split("\n")
    first_three = [i for i, line in enumerate(lines) if line][:3]
    drop = {i for i in first_three if is_credit(lines[i])}
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def remove_translator_credits(text):
    return "\n".join(
        line for line in text.split("\n") if not re.match(r"(?i)translated by\b", line)
    )


# a lone 'i' line is only a stanza number if the poem also has an 'ii' line
def remove_stanza_numbers(text):
    lines = text.split("\n")
    has_ii = "II" in lines or "II." in lines

    def is_number(line):
        if line == "I":
            return has_ii
        return re.fullmatch(r"(?:[0-9]+|[IVXLC]+)\.?", line) is not None

    return "\n".join(line for line in lines if not is_number(line))


def fix_blank_lines(text):
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def clean(poem, source):
    text = fix_unicode(poem)
    text = remove_urls(text)
    text = fix_spaces(text)
    # only perc keeps the title and author credits inside the poem text
    if source == "perc":
        text = remove_title(text)
        text = remove_header_credits(text)
    text = remove_translator_credits(text)
    text = remove_stanza_numbers(text)
    return fix_blank_lines(text)


# copies = same first 80 letters. poems under 40 letters get no key, they'd match by accident
def duplicate_key(text):
    letters = re.sub(r"[^a-z]", "", text.lower())
    return letters[:80] if len(letters) >= 40 else None


# which copy wins: clean before extra, then the more reliable source
def keep_order(row):
    source = (
        f"mteb_gew {row['source_split']}"
        if row["source"] == "mteb_gew"
        else row["source"]
    )
    return (row["quality"] != "clean", SOURCE_PRIORITY.index(source), row["poem_id"])


def find_duplicates(df):
    removed = {}
    for _, copies in df.groupby(df["text"].map(duplicate_key)):
        if len(copies) < 2:
            continue
        perc = copies[copies["source"] == "perc"]
        if perc["label"].nunique() > 1:
            for i in perc.index:
                removed[i] = "PERC copies with different labels: " + ", ".join(
                    perc["poem_id"]
                )
            copies = copies.drop(perc.index)
        best_first = sorted(copies.index, key=lambda i: keep_order(copies.loc[i]))
        for i in best_first[1:]:
            removed[i] = f"duplicate of {copies.loc[best_first[0], 'poem_id']}"
    return removed


def main():
    df = pd.concat(
        [
            pd.read_parquet(INPUT_DIR / f"{name}.parquet").assign(_file=name)
            for name in FILES
        ],
        ignore_index=True,
    )

    df["text"] = [clean(poem, source) for poem, source in zip(df["poem"], df["source"])]
    df["n_words"] = df["text"].str.split().str.len()
    df["n_lines"] = df["text"].map(
        lambda text: sum(1 for line in text.split("\n") if line)
    )

    removed = find_duplicates(df)
    duplicates = (
        df.loc[list(removed)].assign(reason=pd.Series(removed)).sort_values("poem_id")
    )
    df = df.drop(index=list(removed))

    OUTPUT_DIR.mkdir(exist_ok=True)
    for name in FILES:
        df[df["_file"] == name].drop(columns="_file").to_parquet(
            OUTPUT_DIR / f"{name}.parquet", index=False
        )
    duplicates[["poem_id", "label", "reason", "text"]].to_csv(
        OUTPUT_DIR / "removed_duplicates.csv", index=False
    )

    print(f"{len(duplicates)} copies removed; {len(df)} poems left")


if __name__ == "__main__":
    main()
