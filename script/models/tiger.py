"""TIGER with tied embeddings and catalogue-constrained beam search."""

import dataclasses
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from ..common import records


PAD_TOKEN = 0
BOS_TOKEN = 1
EOS_TOKEN = 2
SPECIAL_TOKENS = 3


@dataclasses.dataclass(frozen=True)
class SemanticCatalog:
    track_to_codes: dict[str, tuple[int, ...]]
    codes_to_track: dict[tuple[int, ...], str]
    level_sizes: tuple[int, ...]

    @classmethod
    def load(cls, path):
        track_to_codes = {}
        codes_to_track = {}
        maxima = []
        for row in records(path):
            track_id = row.get("track_id") if isinstance(row, dict) else None
            if not isinstance(track_id, str) or not track_id.strip() or track_id in track_to_codes:
                raise ValueError(f"Missing or duplicate track ID in {path}")
            raw_codes = row.get("codes")
            if isinstance(raw_codes, list) and row.get("dedup_code") is not None:
                raw_codes = [*raw_codes, row["dedup_code"]]
            if (not isinstance(raw_codes, list) or not raw_codes
                    or any(type(code) is not int or code < 0 for code in raw_codes)):
                raise ValueError(f"Invalid codes for {track_id}")
            codes = tuple(raw_codes)
            if codes in codes_to_track:
                raise ValueError(f"Duplicate Semantic ID {codes}")
            if not maxima:
                maxima = list(codes)
            if len(codes) != len(maxima):
                raise ValueError(f"Inconsistent Semantic ID length for {track_id}")
            maxima = [max(a, b) for a, b in zip(maxima, codes)]
            track_to_codes[track_id] = codes
            codes_to_track[codes] = track_id
        if not track_to_codes:
            raise ValueError(f"Empty catalogue {path}")
        return cls(track_to_codes, codes_to_track, tuple(v + 1 for v in maxima))

    @property
    def hierarchies(self) -> int:
        return len(self.level_sizes)

    @property
    def vocab_size(self) -> int:
        return SPECIAL_TOKENS + sum(self.level_sizes)

    def token(self, level: int, code: int) -> int:
        if level < 0 or level >= self.hierarchies:
            raise ValueError(f"Invalid hierarchy {level}")
        if code < 0 or code >= self.level_sizes[level]:
            raise ValueError(f"Invalid code {code} at hierarchy {level}")
        return SPECIAL_TOKENS + sum(self.level_sizes[:level]) + code

    def encode_track(self, track_id: str) -> list[int]:
        codes = self.track_to_codes[track_id]
        return [self.token(level, code) for level, code in enumerate(codes)]

    def encode_history(self, track_ids: Sequence[str], max_history: int) -> list[int]:
        tokens: list[int] = []
        for track_id in track_ids[-max_history:]:
            tokens.extend(self.encode_track(track_id))
        return tokens


def collate(batch: Sequence[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, ...]:
    max_source = max(len(example[0]) for example in batch)
    source_tensor = torch.full((len(batch), max_source), PAD_TOKEN, dtype=torch.long)
    decoder_inputs = []
    labels = []
    for row, (source, target) in enumerate(batch):
        source_tensor[row, : len(source)] = torch.tensor(source, dtype=torch.long)
        decoder_inputs.append([BOS_TOKEN, *target])
        labels.append([*target, EOS_TOKEN])
    return (
        source_tensor,
        torch.tensor(decoder_inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


@dataclasses.dataclass(frozen=True)
class TigerConfig:
    vocab_size: int
    d_model: int
    nhead: int
    num_encoder_layers: int
    num_decoder_layers: int
    dim_feedforward: int
    dropout: float
    max_source_tokens: int
    max_target_tokens: int


class TigerModel(nn.Module):
    def __init__(self, config: TigerConfig) -> None:
        super().__init__()
        if config.d_model % config.nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=PAD_TOKEN)
        self.source_position = nn.Embedding(config.max_source_tokens, config.d_model)
        self.target_position = nn.Embedding(config.max_target_tokens, config.d_model)
        self.transformer = nn.Transformer(
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output.weight = self.embedding.weight

    def _embed(self, tokens: torch.Tensor, positions: nn.Embedding) -> torch.Tensor:
        position_ids = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        return self.embedding(tokens) * math.sqrt(self.config.d_model) + positions(position_ids)

    def encode(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padding = source.eq(PAD_TOKEN)
        embedded = self._embed(source, self.source_position)
        memory = self.transformer.encoder(
            embedded, src_key_padding_mask=padding
        )
        return memory, padding

    def decode(
        self,
        decoder_input: torch.Tensor,
        memory: torch.Tensor,
        source_padding: torch.Tensor,
    ) -> torch.Tensor:
        length = decoder_input.shape[1]
        causal = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=decoder_input.device),
            diagonal=1,
        )
        hidden = self.transformer.decoder(
            self._embed(decoder_input, self.target_position),
            memory,
            tgt_mask=causal,
            tgt_is_causal=True,
            memory_key_padding_mask=source_padding,
        )
        return self.output(hidden)

    def decode_step(self, tokens, memory, padding, cache, step):
        """Decode one new token per beam for this pre-norm decoder in eval mode."""
        if self.training:
            raise RuntimeError("Incremental decoding requires eval mode")
        batch, beams = tokens.shape
        x = self.embedding(tokens) * math.sqrt(self.config.d_model) + self.target_position.weight[step]
        decoder = self.transformer.decoder
        histories = []
        for i, layer in enumerate(decoder.layers):
            # Causal attention leaves earlier states unchanged. Only the new query
            # needs to attend to the prefix of its own beam.
            query = layer.norm1(x).unsqueeze(2)
            history = query if cache is None else torch.cat((cache[i], query), dim=2)
            histories.append(history)
            keys = history.flatten(0, 1)
            update = layer.self_attn(query.flatten(0, 1), keys, keys, need_weights=False)[0]
            x = x + update.view(batch, beams, -1)
            # Beams share the same encoder memory. Attend with beams as the query
            # dimension so K/V projections are computed once per example.
            x = x + layer.multihead_attn(layer.norm2(x), memory, memory,
                                        key_padding_mask=padding, need_weights=False)[0]
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        return self.output(decoder.norm(x)), histories

    def forward(self, source: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        memory, padding = self.encode(source)
        return self.decode(decoder_input, memory, padding)


def catalogue_trie(catalog: SemanticCatalog) -> dict[Any, Any]:
    root: dict[Any, Any] = {}
    for codes, track_id in catalog.codes_to_track.items():
        node = root
        for code in codes:
            node = node.setdefault(code, {})
        node["track_id"] = track_id
    return root


class BeamSearch:
    """Batched constrained search. Only the final track indices leave the device."""

    def __init__(self, catalog, device):
        nodes = [catalogue_trie(catalog)]
        self.levels = []
        for level in range(catalog.hierarchies):
            # Index children in catalogue insertion order to preserve tie breaks.
            width = max(map(len, nodes))
            tokens = np.zeros((len(nodes), width), dtype=np.int64)
            offsets = np.empty(len(nodes), dtype=np.int64)
            children = []
            for row, node in enumerate(nodes):
                offsets[row] = len(children)
                tokens[row, :len(node)] = [catalog.token(level, code) for code in node]
                children.extend(node.values())
            self.levels.append((torch.as_tensor(tokens, device=device),
                                torch.as_tensor(offsets, device=device), len(children)))
            nodes = children
        self.tracks = [node["track_id"] for node in nodes]

    @torch.inference_mode()
    def rank(self, model, source, beam_size, k):
        memory, padding = model.encode(source)
        rows = torch.arange(len(source), device=source.device)[:, None]
        nodes = torch.zeros_like(rows)
        tokens = torch.full_like(nodes, BOS_TOKEN)
        scores = torch.zeros_like(nodes, dtype=torch.float64)
        cache = None
        for step, (table, offsets, count) in enumerate(self.levels):
            logits, histories = model.decode_step(tokens, memory, padding, cache, step)
            choices = table[nodes]
            logp = torch.log_softmax(logits.float(), dim=-1).gather(2, choices)
            logp.masked_fill_(choices == PAD_TOKEN, -torch.inf)
            candidates = (scores.unsqueeze(-1) + logp).flatten(1)
            # Every prefix has a continuation, so at least min(beam_size, count)
            # candidates are valid even if some branches are narrow.
            order = candidates.argsort(descending=True, stable=True)[:, :min(beam_size, count)]
            scores = candidates.gather(1, order)
            parent = order // table.size(1)
            nodes = offsets[nodes.gather(1, parent)] + order % table.size(1)
            tokens = choices.flatten(1).gather(1, order)
            cache = [layer[rows, parent] for layer in histories]

        logits, _ = model.decode_step(tokens, memory, padding, cache, len(self.levels))
        scores += torch.log_softmax(logits.float(), dim=-1)[:, :, EOS_TOKEN]
        order = scores.argsort(descending=True, stable=True)[:, :k]
        return [[self.tracks[index] for index in row] for row in nodes.gather(1, order).tolist()]


@torch.inference_mode()
def constrained_beam(
    model: TigerModel,
    catalog: SemanticCatalog,
    trie: dict[Any, Any],
    history_track_ids: Sequence[str],
    *,
    max_history: int,
    beam_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    source_tokens = catalog.encode_history(history_track_ids, max_history)
    source = torch.tensor([source_tokens], dtype=torch.long, device=device)
    memory, source_padding = model.encode(source)
    beams: list[tuple[list[int], dict[Any, Any], float]] = [([], trie, 0.0)]
    for level in range(catalog.hierarchies):
        candidates: list[tuple[list[int], dict[Any, Any], float]] = []
        decoder_rows = [
            [BOS_TOKEN]
            + [catalog.token(index, code) for index, code in enumerate(codes)]
            for codes, _, _ in beams
        ]
        decoder_input = torch.tensor(decoder_rows, dtype=torch.long, device=device)
        beam_count = len(beams)
        logits = model.decode(
            decoder_input,
            memory.expand(beam_count, -1, -1),
            source_padding.expand(beam_count, -1),
        )[:, -1]
        log_probabilities = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for beam_index, (codes, node, score) in enumerate(beams):
            for code, child in node.items():
                if code == "track_id":
                    continue
                token = catalog.token(level, int(code))
                candidates.append(
                    (
                        codes + [int(code)],
                        child,
                        score + float(log_probabilities[beam_index, token]),
                    )
                )
        candidates.sort(key=lambda value: value[2], reverse=True)
        beams = candidates[:beam_size]
        if not beams:
            break
    if beams:
        decoder_rows = [
            [BOS_TOKEN]
            + [catalog.token(index, code) for index, code in enumerate(codes)]
            for codes, _, _ in beams
        ]
        decoder_input = torch.tensor(decoder_rows, dtype=torch.long, device=device)
        beam_count = len(beams)
        eos_log_probabilities = torch.log_softmax(
            model.decode(
                decoder_input,
                memory.expand(beam_count, -1, -1),
                source_padding.expand(beam_count, -1),
            )[:, -1].float(),
            dim=-1,
        )[:, EOS_TOKEN].cpu().numpy()
        beams = [
            (codes, node, score + float(eos_log_probabilities[index]))
            for index, (codes, node, score) in enumerate(beams)
        ]
        beams.sort(key=lambda value: value[2], reverse=True)
    predictions = []
    for _, node, score in beams:
        track_id = node.get("track_id")
        if track_id is not None:
            predictions.append((str(track_id), score))
    return predictions
