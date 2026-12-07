# Attention-Based BiLSTMs with a Line-Position Bias for Emotion Recognition in English Poetry

Predict the main emotion (one of 9) of an English poem with an attention-based BiLSTM over frozen GloVe vectors.
Our addition to the model is a learned line-position bias: 10 numbers added to the attention score of each word,
depending on which part of the poem the word is in. We compare it with an averaged-GloVe MLP baseline and
with ablations (no line bias, mean pooling, class-weighted loss, clean poems only).

AI7102 Introduction to Deep Learning, MBZUAI, Fall 2026.
Team: Moldir Azhimukhanbet, Akmaral Bolatkyzy, Ruslan Tasmukhanov.

## Quick start: the demo

```bash
pip install -r requirements.txt
python demo.py
```

`demo.py` loads the trained Att-BLSTM (seed 42, committed in `training/checkpoints/`), predicts the emotion of
5 test poems and prints the true emotion, the predicted emotion and the 5 words with the most attention.
It needs no GPU and no GloVe file, because the GloVe vectors are stored inside the checkpoint.

## Folder structure

```
.
├── demo.py                         demo: trained model on 5 test poems
├── requirements.txt                Python packages
├── dataset_analysis/
│   ├── build_english_dataset.py    step 0: combine the 3 datasets, remove exact copies
│   ├── README.md                   survey of the poetry datasets we looked at
│   └── data/                       PERC_mendelly.xlsx (input) and english_combined.parquet (output)
├── preprocessing/
│   ├── step1_labels/               filter_emotions.py: map every poem to one of our 9 classes
│   ├── step2_cleaning/             clean_text.py: clean the text, remove near copies
│   └── step3_splits/               make_splits.py: 70/15/15 train/val/test split
│                                   (each step writes its result to its own output/ folder)
├── training/
│   ├── text_pipeline.py            poem -> word ids and line numbers, vocabulary, padding
│   ├── glove.py                    frozen GloVe 300d vectors for the vocabulary
│   ├── baseline_mlp.py             baseline: averaged-GloVe MLP
│   ├── bilstm_attention.py         main model: Att-BLSTM with the line-position bias
│   ├── train.py                    train and test one model (one seed)
│   ├── tune.py                     grid search on val macro-F1
│   ├── hparams/                    tuned values (baseline.json, bilstm.json) and the full grids (*_grid.csv)
│   ├── download_glove.sh           downloads glove.6B.300d.txt
│   ├── run_tuning.sh               both grid searches
│   ├── run_experiments.sh          every run of Table 3 (3 seeds each), then the evaluation
│   ├── checkpoints/                seed-42 Att-BLSTM checkpoint (used by demo.py and heatmaps.py)
│   └── results/                    scores and test predictions of every run
├── evaluation/
│   ├── evaluate.py                 Table 3, Figures 1 and 2, paired bootstrap
│   ├── heatmaps.py                 attention heatmaps of 6 test poems
│   └── output/                     the tables and figures
├── logs/                           logs of the tuning and training runs
└── report/                         report source (main.tex, references.bib)
```

## Where each part of the report is in the code

| Report | Code |
|---|---|
| 3.1 Data: combine PERC + two PoetryMTEB datasets | [dataset_analysis/build_english_dataset.py](dataset_analysis/build_english_dataset.py) |
| 3.1 Data: 9 classes, clean vs. extra poems | [preprocessing/step1_labels/filter_emotions.py](preprocessing/step1_labels/filter_emotions.py) |
| 3.1 Data: text cleaning, copies (first 80 letters) | [preprocessing/step2_cleaning/clean_text.py](preprocessing/step2_cleaning/clean_text.py) |
| 4.1 Setup: 70/15/15 split stratified by emotion and source | [preprocessing/step3_splits/make_splits.py](preprocessing/step3_splits/make_splits.py) |
| 3.2 Input: words, line numbers, vocabulary, 1000-word limit | [training/text_pipeline.py](training/text_pipeline.py) |
| 3.2 Frozen GloVe 300d, random vectors for unknown words | [training/glove.py](training/glove.py) |
| 3.2 Baseline: averaged-GloVe MLP (Eq. 1) | [training/baseline_mlp.py](training/baseline_mlp.py) |
| 3.2 Att-BLSTM + line-position bias (Eq. 2), ablations | [training/bilstm_attention.py](training/bilstm_attention.py) |
| 3.3 Training: loss (Eq. 3), Adam, early stopping | [training/train.py](training/train.py) |
| 3.3 Tuning: grid search on val macro-F1 | [training/tune.py](training/tune.py), tuned values in [training/hparams/](training/hparams/) |
| 4 Results: Table 3, Figures 1 and 2, paired bootstrap | [evaluation/evaluate.py](evaluation/evaluate.py) |
| Attention heatmaps | [evaluation/heatmaps.py](evaluation/heatmaps.py) |

The 4 model names used by `train.py --model`:

| Name | Report |
|---|---|
| `baseline` | Averaged-GloVe MLP |
| `bilstm` | Att-BLSTM + line bias (`--class-weights` and `--clean-only` give the other two ablations) |
| `bilstm_no_line_bias` | Att-BLSTM, no line bias |
| `bilstm_mean` | mean pooling, no bias |

## Datasets

All three datasets are public. You don't need to download anything by hand.

| Dataset | Labels | How to get it |
|---|---|---|
| PERC (Poem Emotion Recognition Corpus), [Mendeley Data](https://data.mendeley.com/datasets/n9vbc8g9cx/1), CC BY 4.0 | human experts | already in the repo: `dataset_analysis/data/PERC_mendelly.xlsx` |
| PoetryMTEB GEW, [Hugging Face](https://huggingface.co/datasets/PoetryMTEB/MultilingualPoetryGEWEmotionClassification) | 5 humans (gold), 3 LLMs (silver), 1 LLM (train) | downloaded by `build_english_dataset.py` |
| PoetryMTEB Emotion, [Hugging Face](https://huggingface.co/datasets/PoetryMTEB/MultilingualPoetryEmotionClassification) | 1 LLM | downloaded by `build_english_dataset.py` |

The output of every data step (the `.parquet` files) is committed, so training can start without
rebuilding the data. GloVe (`glove.6B.300d.txt`, Stanford, ~800 MB zip) is not committed;
`training/download_glove.sh` downloads it and the run scripts call it for you.

## Setup

Python 3.10 or newer. A CUDA GPU is used if there is one; everything also runs on a CPU, only slower.

```bash
git clone <this repository> && cd poetry_emotion_classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash training/download_glove.sh   # only needed for training and tuning, not for demo.py
```

## Run everything

Run from the repo root. Each step uses the outputs of the step before it.

```bash
# Data (report 3.1). Optional: the outputs are already committed.
python dataset_analysis/build_english_dataset.py
python preprocessing/step1_labels/filter_emotions.py
python preprocessing/step2_cleaning/clean_text.py
python preprocessing/step3_splits/make_splits.py

# Tuning (report 3.3): 36 baseline runs + 24 BiLSTM runs. Writes training/hparams/.
bash training/run_tuning.sh

# Every run of Table 3 (6 configurations x 3 seeds), then evaluate.py
bash training/run_experiments.sh

# Attention heatmaps and the demo
python evaluation/heatmaps.py
python demo.py
```

To check the results without training, use the committed checkpoint and results:

```bash
python evaluation/evaluate.py    # Table 3, Figures 1 and 2, bootstrap -> evaluation/output/
python evaluation/heatmaps.py    # heatmaps -> evaluation/output/heatmaps/
python demo.py
```

## Reproducibility

- Every random step has a fixed seed: the split (42), the random vectors for unknown words (42), the tuning
  runs (42), the training runs (42, 43, 44; they change the starting weights and the batch order) and the
  bootstrap (0).
- The tuned values are in `training/hparams/*.json`, and every grid result is in `training/hparams/*_grid.csv`.
- Each training run saves its scores and every test prediction in `training/results/`, and its log in `logs/`.
- GPU training is not bit-for-bit deterministic, so a new run can differ slightly from the committed results.

## Code we built on

The project does not start from an existing codebase. The model follows the
Att-BLSTM of Zhou et al. (2016), implemented in PyTorch from the paper. The random vectors for unknown words
follow Kim (2014). We use the pre-trained GloVe vectors of Pennington et al. (2014) without changing them.
