import re

import torch

# id 0 is padding, id 1 is an unknown word
PAD, UNK = 0, 1
MAX_WORDS = 1000


def tokenize(line):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", line.lower())


# training poems only, val and test words must not leak in
def build_vocab(train_texts):
    words = {word for text in train_texts for word in tokenize(text)}
    return ["<pad>", "<unk>"] + sorted(words)


class TextPipeline:
    def __init__(self, vocab):
        self.vocab = vocab
        self.word_to_id = {word: i for i, word in enumerate(vocab)}

    # every word with its line number, empty lines are skipped
    def words(self, text):
        lines = [line for line in text.split("\n") if line.strip()]
        pairs = [
            (word, line_number)
            for line_number, line in enumerate(lines)
            for word in tokenize(line)
        ]
        return pairs[:MAX_WORDS]

    def encode(self, text):
        pairs = self.words(text)
        word_ids = [self.word_to_id.get(word, UNK) for word, _ in pairs]
        line_ids = [line_number for _, line_number in pairs]
        return word_ids, line_ids


def pad_batch(examples):
    lengths = torch.tensor([len(word_ids) for word_ids, _, _ in examples])
    word_ids = torch.full((len(examples), int(lengths.max())), PAD)
    line_ids = torch.zeros_like(word_ids)
    for i, (poem_word_ids, poem_line_ids, _) in enumerate(examples):
        word_ids[i, : len(poem_word_ids)] = torch.tensor(poem_word_ids)
        line_ids[i, : len(poem_line_ids)] = torch.tensor(poem_line_ids)
    labels = torch.tensor([label for _, _, label in examples])
    return {
        "word_ids": word_ids,
        "line_ids": line_ids,
        "lengths": lengths,
        "labels": labels,
    }
