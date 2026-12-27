"""Causal next-track generation with the full pretrained Qwen3 language model."""

import numpy as np
import torch
from torch.nn import functional as F

from ..models.tiger import BOS_TOKEN, PAD_TOKEN, catalogue_trie
from ..tasks import groups


def pretrained(cfg, catalog):
    from transformers import Qwen3ForCausalLM

    model = Qwen3ForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=torch.float32,
    )
    # Preserve every pretrained token. New rows represent level-specific codes
    # and special tokens from the same catalogue as TIGER.
    model.resize_token_embeddings(model.config.vocab_size + catalog.vocab_size,
                                  mean_resizing=False)
    return model


def restore(state):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    model = Qwen3ForCausalLM(Qwen3Config.from_dict(state["qwen3_config"]))
    model.load_state_dict(state["model"])
    return model


class NextTrack:
    def __init__(self, model, split, catalog):
        self.model = model
        self.split = split
        self.catalog = catalog
        self.offset = model.config.vocab_size - catalog.vocab_size
        self.depth = catalog.hierarchies
        if (split.settings["max_history"] + 1) * self.depth > model.config.max_position_embeddings:
            raise ValueError("History and target exceed the Qwen3 context length")
        self.tokens = [[]] + [
            [self.offset + t for t in catalog.encode_track(track)] for track in split.tracks
        ]

    def prefix(self, pos):
        history = [token for item in self.split.history(pos) for token in self.tokens[item]]
        return [*history, self.offset + BOS_TOKEN]

    def batch(self, positions):
        # Left padding aligns the separator and the fixed-width answer. At each
        # supervised position the causal decoder sees only earlier answer codes.
        labels = [self.tokens[self.split.item[p]] for p in positions]
        rows = [self.prefix(p) + target[:-1] for p, target in zip(positions, labels)]
        inputs, mask = self._pad(rows)
        return inputs, mask, torch.tensor(labels, device=self.model.device)

    def _pad(self, rows):
        width = max(map(len, rows))
        pad = self.offset + PAD_TOKEN
        inputs = torch.tensor([[pad] * (width - len(row)) + row for row in rows],
                              device=self.model.device)
        return inputs, inputs.ne(pad)

    def loss(self, positions):
        inputs, mask, targets = self.batch(positions)
        logits = self.model(input_ids=inputs, attention_mask=mask, use_cache=False,
                            logits_to_keep=self.depth).logits
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())

    def _transitions(self):
        """For each depth, map (prefix index, code) to a child index or -1."""
        nodes = [catalogue_trie(self.catalog)]
        tables = []
        for size in self.catalog.level_sizes:
            children = []
            edges = np.full((len(nodes), size), -1, dtype=np.int32)
            for row, node in enumerate(nodes):
                for code, child in node.items():
                    edges[row, code] = len(children)
                    children.append(child)
            tables.append((torch.as_tensor(edges, device=self.model.device), len(children)))
            nodes = children
        return tables, [node["track_id"] for node in nodes]

    @torch.inference_mode()
    def rank(self, positions, beam_size, k, batch_size=1):
        self.model.eval()
        tables, tracks = self._transitions()
        for step, batch in enumerate(groups(positions, batch_size), 1):
            inputs, mask = self._pad([self.prefix(p) for p in batch])
            indices = self._beam(inputs, mask, tables, beam_size)
            for row in indices[:, :k].tolist():
                yield [tracks[i] for i in row]
            if step % 1000 == 0:
                print(f"test={min(step * batch_size, len(positions))}/{len(positions)}", flush=True)

    def _beam(self, inputs, mask, tables, beam_size):
        device = inputs.device
        batch = len(inputs)
        nodes = torch.zeros(batch, 1, device=device, dtype=torch.long)
        scores = torch.zeros_like(nodes, dtype=torch.float32)
        cache = None
        for level, (edges, count) in enumerate(tables):
            output = self.model(input_ids=inputs, attention_mask=mask, past_key_values=cache,
                                use_cache=True, logits_to_keep=1)
            start = self.offset + self.catalog.token(level, 0)
            width = edges.size(1)
            logp = output.logits[:, -1].float().log_softmax(-1)[:, start:start + width]
            children = edges[nodes]
            candidates = scores.unsqueeze(-1) + logp.reshape(batch, -1, width)
            candidates.masked_fill_(children < 0, -torch.inf)
            # Before pruning we have every prefix. After pruning each retained
            # prefix has at least one child, so this many valid paths always exist.
            scores, choices = candidates.flatten(1).topk(min(beam_size, count))
            parents = choices // width + torch.arange(batch, device=device)[:, None] * nodes.size(1)
            nodes = children.flatten(1).gather(1, choices).long()
            if level + 1 < self.depth:
                # Duplicate or reorder the cached histories with their beams.
                cache = output.past_key_values
                cache.reorder_cache(parents.flatten())
                mask = F.pad(mask.index_select(0, parents.flatten()), (0, 1), value=True)
                inputs = (start + choices % width).reshape(-1, 1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite Qwen3 beam score")
        return nodes
