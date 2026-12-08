import torch
from torch import nn


class LSTM(nn.Module):
    def __init__(
        self,
        lstm_hidden_size,
        dense_hidden_size,
        vocab_size,
        context_len,
        pad_id=0,
        embedding_dim=128,
        train_backwards=True,
    ):
        super().__init__()
        self.train_backwards = train_backwards
        self.pad_id = pad_id
        self.context_len = context_len

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden_size,
            num_layers=3,
            batch_first=True,
        )
        self.fc1 = nn.Linear(in_features=lstm_hidden_size, out_features=dense_hidden_size)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(in_features=dense_hidden_size, out_features=vocab_size)

    def _gather_last_valid(self, lstm_out, token_ids):
        # token_ids shape: (B, T)
        non_pad = (token_ids != self.pad_id).long()
        lengths = non_pad.sum(dim=1)
        last_indices = torch.clamp(lengths - 1, min=0)
        batch_indices = torch.arange(lstm_out.size(0), device=lstm_out.device)
        return lstm_out[batch_indices, last_indices, :]

    def forward(self, token_ids):
        # token_ids: (B, T) int64
        x = self.embedding(token_ids)
        if self.train_backwards:
            x = x.flip(dims=[1])

        lstm_out, _ = self.lstm(x)

        if self.train_backwards:
            lstm_out = lstm_out.flip(dims=[1])

        last_hidden = self._gather_last_valid(lstm_out, token_ids)
        hidden = self.act(self.fc1(last_hidden))
        logits = self.fc2(hidden)
        return logits