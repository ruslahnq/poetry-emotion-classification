from torch import nn

from text_pipeline import PAD

NUM_CLASSES = 9


class AveragedGloveMLP(nn.Module):
    def __init__(self, glove_matrix, hidden_size=128, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            glove_matrix, freeze=True, padding_idx=PAD
        )
        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(glove_matrix.shape[1], hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, NUM_CLASSES),
        )

    def forward(self, word_ids, line_ids, lengths):
        vectors = self.embedding(word_ids)
        # average over the real words only, padding is left out
        is_word = (word_ids != PAD).unsqueeze(-1).float()
        average = (vectors * is_word).sum(dim=1) / is_word.sum(dim=1)
        return self.mlp(average)
