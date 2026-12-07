import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))
from text_pipeline import pad_batch  # noqa: E402
from train import CLASSES, load_checkpoint  # noqa: E402

CHECKPOINT = (
    ROOT / "training" / "checkpoints" / "bilstm_clean+extra_plain_tuned_seed42.pt"
)
TEST_FILE = ROOT / "preprocessing" / "step3_splits" / "output" / "test.parquet"
N_POEMS = 5
TOP_WORDS = 5


def main():
    model, pipeline = load_checkpoint(CHECKPOINT)
    poems = pd.read_parquet(TEST_FILE).sample(N_POEMS, random_state=42)

    batch = pad_batch(
        [
            (*pipeline.encode(text), label)
            for text, label in zip(poems["text"], poems["label_id"])
        ]
    )
    with torch.no_grad():
        scores = model(batch["word_ids"], batch["line_ids"], batch["lengths"])
    predictions = scores.argmax(dim=1)
    attention = model.last_attention

    correct = 0
    for i, (text, label) in enumerate(zip(poems["text"], poems["label_id"])):
        words = [word for word, _ in pipeline.words(text)]
        weights = attention[i, : len(words)]
        # the words with the most attention (padding is already cut off)
        top = weights.argsort(descending=True)[:TOP_WORDS]
        predicted = predictions[i].item()
        correct += predicted == label

        print(f'\nPoem {i + 1}: "{text.splitlines()[0][:70]}" ...')
        print(
            f"  true: {CLASSES[label]:<18} predicted: {CLASSES[predicted]:<18} "
            f"{'correct' if predicted == label else 'wrong'}"
        )
        print(
            f"  most attention: {', '.join(f'{words[j]} ({weights[j].item():.2f})' for j in top)}"
        )

    print(f"\n{correct} of {N_POEMS} poems predicted correctly")


if __name__ == "__main__":
    main()
