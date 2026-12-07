# Dataset analysis

Entry counts, emotion labels and training features for the poetry emotion datasets considered for this project. MELD (#9) is TV dialogue, not poetry; it is included as a possible source for transfer learning. The numbers come from exploration scripts run on 2026-10-31 (kept in the git history, not in the final code).

## Overview

| # | Dataset | Unit | Language(s) | Entries | English entries | Labels | Labelled by | Licence |
|---|---|---|---|---|---|---|---|---|
| 1 | Poems Dataset (NLP), PoemHunter | poem | English (per HF card) | 20,657 (6,322 forms + 14,335 topics) | all (not verified per poem) | none (topic / form folders) | — | CC0 (Kaggle), MIT (HF mirror) |
| 2 | PERC | poem | English | 716 | 716 | 9 emotions, single-label | human experts | CC BY 4.0 |
| 3 | Poem Sentiment | verse (one line) | English | 1,101 | 1,101 | 4 sentiment classes, single-label | experts | CC BY 4.0 |
| 4 | PO-EMO | poem, labelled per line | English, German | EN 64 poems / 1,240 lines; DE 154 poems / 3,507 lines | 64 poems / 1,240 lines | 9 aesthetic emotions, per line, 2 annotators | human annotators | none in repo |
| 5 | Ozziey/poems_dataset | poem | English | 450 | 450 | 7 emotions + scores | a classifier (argmax of scores) | AFL-3.0 |
| 6 | Arabic Poetry Emotions | poem | Arabic | 9,452 (9,449 labelled) | 0 | 3 emotions, single-label | not stated in repo | none in repo |
| 7 | PoetryMTEB Emotion | poem | 38 | 5,494 | 180 | 20 GEW + Other, multi-label | LLM (`gemini-3-flash-preview`) | CC BY-NC 4.0 |
| 8 | PoetryMTEB GEW | poem | 24 | 24,302 | 1,572 | 20 GEW + Other, multi-label | train: LLM; silver: 3-LLM vote; gold: 5 humans | CC BY-NC-SA 4.0 |
| 9 | MELD | utterance (dialogue turn) | English | 13,708 | 13,708 | 7 emotions + 3 sentiments, single-label | human annotators | GPL-3.0 |
| 10 | ABIEMO (analysed 2026-11-22, **excluded** 2026-11-23) | poem | English | 2,334 | 2,334 | 5 emotions, single-label | "manually annotated" (method not documented) | unknown |

Datasets 7 and 8 come from the same organisation and have similar names, but they are different datasets (different sizes, languages and fields). They share many English poems, so the build script removes copies.

### Not analysed (no public data)

- Khattak et al. (2022), *Multimedia Tools and Applications*: https://link.springer.com/article/10.1007/s11042-022-12902-3
- Ahmad et al. (2020), *IEEE Access*: https://ieeexplore.ieee.org/document/9066983/

### Considered and rejected (2026-11-22)

| Dataset | Why not used |
|---|---|
| [Emotion-Categorized Poetry](https://www.kaggle.com/datasets/rohithkumarsaravanan/emotion-categorized-poetry-dataset) (Kaggle) | 1,811 single sentences of 8–15 words, not poems; they look machine-written; labelling and licence not stated |
| [AutoCompose](https://github.com/prajwalcr/AutoCompose) (GitHub) | Gutenberg poems labelled automatically by counting NRC EmoLex words, not by people; 3 of its 8 Plutchik emotions have no class in our scheme |
| [jnb666/poems](https://huggingface.co/datasets/jnb666/poems) (Hugging Face) | Poetry Foundation poems with no emotion labels |
| ABIEMO (Kaggle; used 2026-11-22, excluded 2026-11-23) | Distribution shift: its class mix differs strongly from our other sources (mostly Fear and Sadness; no Love, Pride/Courage or Contentment/Peace), and its labels agree with PERC on only 12% of shared poems. |

## What we used

We combined PERC (2) with the English poems of PoetryMTEB GEW (8) and PoetryMTEB Emotion (7):
[build_english_dataset.py](build_english_dataset.py) writes [data/english_combined.parquet](data/english_combined.parquet)
(2,327 poems). After the label filtering and cleaning in [preprocessing/](../preprocessing/), 2,284 poems remain.
See report Section 3.1 and Table 1 for the label mapping.

Licence: GEW is CC BY-NC-SA 4.0 and Emotion is CC BY-NC 4.0, so the combined file is for non-commercial use only.
