"""SASRec and GRU4Rec with train-only negative sampling."""

import math
import random
from bisect import bisect_right
from itertools import islice
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SASRecNegatives:
    """Uniform draws from train items outside the listener's entire train profile."""

    def __init__(self, pool: list[int], profiles: dict[int, set[int]]) -> None:
        self.pool = pool
        positions = {item: index for index, item in enumerate(pool)}
        # The i-th forbidden position becomes a gap after removing the i earlier
        # forbidden positions. A single binary search skips all gaps, even adjacent ones.
        self.gaps = {
            user: [positions[item] - i for i, item in enumerate(sorted(items))]
            for user, items in profiles.items()
        }

    def draw(self, users: Sequence[int], count: int, rng: random.Random) -> torch.Tensor:
        rows = []
        for user in users:
            gaps = self.gaps[user]
            available = len(self.pool) - len(gaps)
            if not available:
                # This user heard every train item. Padding marks absent negative terms.
                rows.append([0] * count)
                continue
            draws = (rng.randrange(available) for _ in range(count))
            rows.append([self.pool[d + bisect_right(gaps, d)] for d in draws])
        return torch.tensor(rows, dtype=torch.long)


def collate_ids(histories: Sequence[list[int]], targets: Sequence[int] | None = None) -> tuple[torch.Tensor, ...]:
    source = nn.utils.rnn.pad_sequence([torch.tensor(row) for row in histories], batch_first=True)
    return (source,) if targets is None else (source, torch.tensor(targets))


class ItemRanker(nn.Module):
    """SASRec with tied embeddings, or GRU4Rec with an independent item projection."""

    def __init__(
        self, method: str, item_count: int, max_history: int, hidden_size: int,
        layers: int, dropout: float, heads: int | None = None,
    ) -> None:
        super().__init__()
        self.method = method
        self.output_activation = "tanh" if method == "gru4rec" else "linear"
        self.embedding = nn.Embedding(item_count + 1, hidden_size, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        if method == "sasrec":
            self.position = nn.Embedding(max_history, hidden_size)
            nn.init.normal_(self.embedding.weight[1:], std=0.02)
            nn.init.normal_(self.position.weight, std=0.02)
            layer = nn.TransformerEncoderLayer(
                hidden_size, heads, dim_feedforward=hidden_size, dropout=dropout,
                batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(hidden_size),
                                                 enable_nested_tensor=False)
            self.output_weight = None
            self.output_bias = None
        else:
            self.encoder = nn.GRU(hidden_size, hidden_size, num_layers=layers, batch_first=True,
                                  dropout=dropout if layers > 1 else 0.0)
            output = nn.Linear(hidden_size, item_count + 1)
            self.output_weight = output.weight
            self.output_bias = output.bias

    def encode(self, source: torch.Tensor) -> torch.Tensor:
        lengths = source.ne(0).sum(dim=1)
        embedded = self.embedding(source)
        if self.method == "sasrec":
            positions = torch.arange(source.shape[1], device=source.device)
            causal_mask = positions[None, :] > positions[:, None]
            states = self.dropout(embedded * math.sqrt(self.embedding.embedding_dim) + self.position(positions))
            states = self.encoder(states, mask=causal_mask)
        else:
            states, _ = self.encoder(self.dropout(embedded))
            states = self.dropout(states)
        # Right padding follows the last state and cannot affect it.
        return states[torch.arange(len(source), device=source.device), lengths - 1]

    def session_step(self, source, parents, previous):
        """Carry detached GRU states between successive steps of the same session."""
        hidden = None
        if previous is not None:
            indices = torch.tensor(parents, device=source.device)
            hidden = previous.index_select(1, indices.clamp_min(0))
            hidden[:, indices < 0] = 0
        embedded = self.dropout(self.embedding(source))
        if source.shape[1] > 1:
            # All GRU layers must stop at the last real item, including for a
            # short session which happens to be batched with a replayed window.
            embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, source.ne(0).sum(1).cpu(), batch_first=True, enforce_sorted=False,
            )
        _, hidden = self.encoder(embedded, hidden)
        return self.dropout(hidden[-1]), hidden.detach()

    @property
    def score_weights(self) -> torch.Tensor:
        return self.embedding.weight if self.output_weight is None else self.output_weight

    def all_scores(self, states: torch.Tensor) -> torch.Tensor:
        bias = self.output_bias[1:] if self.output_bias is not None else None
        return self._activate(F.linear(states, self.score_weights[1:], bias))

    def _activate(self, scores: torch.Tensor) -> torch.Tensor:
        return scores.float().tanh() if self.output_activation == "tanh" else scores

    def _scores(self, states: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        scores = (states[:, None] * self.score_weights[items]).sum(dim=-1)
        return self._activate(scores if self.output_bias is None else scores + self.output_bias[items])

    def sasrec_loss(self, states, target, negative_ids):
        positive = self._scores(states, target[:, None]).float()
        negative = self._scores(states, negative_ids).float()
        # 0 is padding, never a negative track.
        return F.softplus(-positive).mean() + (F.softplus(negative) * negative_ids.ne(0)).mean()

    def gru4rec_loss(self, states, target, pool):
        # Repeated targets in other sessions retain their frequency, but no
        # occurrence of a row's own positive may serve as its negative.
        valid = target[:, None] != target[None, :]
        in_batch = bool(valid.any())
        if not in_batch:
            # Singleton and homogeneous batches have no usable in-batch pair.
            index = torch.searchsorted(pool, target)[:, None]
            draws = torch.randint(len(pool) - 1, (len(target), 1), device=target.device)
            negative_ids = pool[draws + (draws >= index)]
            negative = self._scores(states, negative_ids)
            positive = self._scores(states, target[:, None])
        else:
            scores = self._activate(F.linear(states, self.output_weight[target], self.output_bias[target]))
            positive = scores.diagonal()[:, None]
            negative = scores
        loss = (negative - positive).sigmoid() + negative.square().sigmoid()
        if in_batch:
            return ((loss * valid).sum(1) / valid.sum(1)).mean()
        return loss.mean()

    def rank(
        self, source: torch.Tensor, top_k: int,
    ) -> list[list[tuple[int, float]]]:
        logits = self.all_scores(self.encode(source)).float()
        scores, indices = logits.topk(min(top_k, logits.shape[1]))
        return [
            [(index + 1, score) for index, score in zip(row_indices, row_scores) if math.isfinite(score)]
            for row_indices, row_scores in zip(indices.tolist(), scores.tolist())
        ]



def session_batches(split, positions, batch_size, rng):
    """Shuffle whole sessions. Reset or replay after a timestamp tie or a sliding window."""
    boundaries = np.flatnonzero(np.diff(split.session[positions])) + 1
    runs = list(zip([0, *boundaries], [*boundaries, len(positions)]))
    rng.shuffle(runs)
    pending = iter(runs)
    active = [(start, stop, -1) for start, stop in islice(pending, batch_size)]
    while active:
        batch, following = [], []
        for i, stop, parent in active:
            pos = positions[i]
            history = split.history(pos)
            if parent >= 0:
                previous = positions[i - 1]
                # A detached hidden state is reusable only when the new history
                # exactly appends the previous target, without dropping any input.
                if (split.right[pos] == previous + 1 and split.right[previous] == previous
                        and previous - split.left[pos] < split.settings["max_history"]):
                    history = history[-1:]
                else:
                    parent = -1
            batch.append((history, int(split.item[pos]), parent))
            if i + 1 < stop:
                following.append((i + 1, stop, len(batch) - 1))
            else:
                replacement = next(pending, None)
                if replacement is not None:
                    following.append((*replacement, -1))
        yield batch
        active = following
