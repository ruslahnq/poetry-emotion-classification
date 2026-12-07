import numpy as np
import torch

from text_pipeline import PAD, UNK

GLOVE_DIM = 300


def load_glove(path, vocab):
    # words glove doesn't know get a fixed random vector, padding gets zeros
    rng = np.random.default_rng(42)
    matrix = rng.uniform(-0.25, 0.25, size=(len(vocab), GLOVE_DIM)).astype(np.float32)
    matrix[PAD] = 0

    word_to_id = {word: i for i, word in enumerate(vocab)}
    found = 0
    with open(path, encoding="utf-8") as glove:
        for line in glove:
            word, *numbers = line.split()
            word_id = word_to_id.get(word)
            if word_id is None or word_id in (PAD, UNK):
                continue
            matrix[word_id] = np.array(numbers, dtype=np.float32)
            found += 1

    coverage = found / (len(vocab) - 2)
    print(f"GloVe: found {found} of {len(vocab) - 2} vocabulary words ({coverage:.1%})")
    return torch.from_numpy(matrix), coverage
