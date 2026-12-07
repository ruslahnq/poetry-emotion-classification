import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from text_pipeline import PAD

NUM_CLASSES = 9
OUTPUT_DROPOUT = 0.5
POEM_PARTS = 10


# which tenth of the poem a word is in: floor(10 * line / number of lines)
def poem_part(line_ids):
    lines_in_poem = line_ids.max(dim=1, keepdim=True).values + 1
    return line_ids * POEM_PARTS // lines_in_poem


class BiLSTMAttention(nn.Module):
    def __init__(
        self, glove_matrix, hidden_size=128, dropout=0.3, line_bias=True, attention=True
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding.from_pretrained(
            glove_matrix, freeze=True, padding_idx=PAD
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            glove_matrix.shape[1], hidden_size, batch_first=True, bidirectional=True
        )
        self.lstm_dropout = nn.Dropout(dropout)
        self.w = nn.Linear(hidden_size, 1, bias=False) if attention else None
        # our addition: one learned bias per part of the poem, all starting at 0
        self.line_bias = nn.Parameter(torch.zeros(POEM_PARTS)) if line_bias else None
        self.output_dropout = nn.Dropout(OUTPUT_DROPOUT)
        self.classifier = nn.Linear(hidden_size, NUM_CLASSES)
        self.last_attention = None

    def forward(self, word_ids, line_ids, lengths):
        vectors = self.embedding_dropout(self.embedding(word_ids))

        # packing lets the backward lstm start at the real last word, not at the padding
        packed = pack_padded_sequence(
            vectors, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        states, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(
            states, batch_first=True, total_length=word_ids.shape[1]
        )

        H = states[:, :, : self.hidden_size] + states[:, :, self.hidden_size :]
        H = self.lstm_dropout(H)

        # attention score of each word. with attention off every score is 0,
        # and the softmax turns that into a plain average
        if self.w is not None:
            scores = self.w(torch.tanh(H)).squeeze(-1)
        else:
            scores = torch.zeros(word_ids.shape, device=H.device)
        if self.line_bias is not None:
            scores = scores + self.line_bias[poem_part(line_ids)]
        # padding gets -inf, so its weight after the softmax is 0
        scores = scores.masked_fill(word_ids == PAD, float("-inf"))
        alpha = torch.softmax(scores, dim=1)
        self.last_attention = alpha.detach()

        r = (alpha.unsqueeze(-1) * H).sum(dim=1)
        h_star = torch.tanh(r)

        return self.classifier(self.output_dropout(h_star))
