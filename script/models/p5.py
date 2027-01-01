"""P5's sequential recommendation task with a pretrained T5 backbone."""

from __future__ import annotations

import random
from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from ..common import PROMPTS


def _transformers():
    try:
        from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
    except ImportError as exc:
        raise ValueError('P5 requires transformers and sentencepiece. Install requirements.txt') from exc
    return AutoTokenizer, T5Config, T5ForConditionalGeneration


@dataclass(frozen=True)
class P5Tokens:
    prompt: tuple[int, ...]
    digits: tuple[int, ...]
    separator: tuple[int, ...]
    width: int
    pad: int
    start: int
    eos: int
    choose_prompt: tuple[int, ...] = ()
    verify_prompt: tuple[int, ...] = ()
    candidates: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer, config, item_count: int) -> P5Tokens:
        def encode(value: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(value, add_special_tokens=False))

        # Tokenize fixed-width decimal labels one digit at a time. SentencePiece
        # may otherwise merge digits or emit an extra word-boundary token for 0.
        vocabulary = tokenizer.get_vocab()
        digits = tuple(vocabulary.get(str(digit), -1) for digit in range(10))
        if (len(set(digits)) != 10 or any(digit < 0 or digit in tokenizer.all_special_ids for digit in digits)
                or "".join(tokenizer.decode(list(digits)).split()) != "0123456789"):
            raise ValueError("P5 requires a T5 vocabulary with ten distinct decimal digit tokens")
        if config.eos_token_id != tokenizer.eos_token_id or config.pad_token_id != tokenizer.pad_token_id:
            raise ValueError("P5 tokenizer and model disagree on EOS or padding")
        return cls(
            prompt=encode((PROMPTS / "p5_prompt.txt").read_text(encoding="utf-8").strip()),
            digits=digits,
            separator=encode(","),
            width=len(str(item_count - 1)),
            pad=config.pad_token_id,
            start=config.decoder_start_token_id,
            eos=config.eos_token_id,
            choose_prompt=encode((PROMPTS / "p5_choose_prompt.txt").read_text(encoding="utf-8").strip()),
            verify_prompt=encode((PROMPTS / "p5_verify_prompt.txt").read_text(encoding="utf-8").strip()),
            candidates=encode((PROMPTS / "p5_candidates.txt").read_text(encoding="utf-8").strip()),
        )

    def code(self, index: int, width: int) -> list[int]:
        return [self.digits[int(digit)] for digit in f"{index:0{width}d}"] if width else []

    def _items(self, items: Sequence[int]) -> list[int]:
        result = []
        for index, item in enumerate(items):
            if index:
                result.extend(self.separator)
            result.extend(self.code(item - 1, self.width))
        return result

    def collate(
        self, histories: Sequence[list[int]], targets: Sequence[int] | None = None,
        *, train_pool: list[int] | None = None, rng: random.Random | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Always teach free generation. Only training may add a candidate-based prompt."""
        sources, labels = [], []
        for row, history in enumerate(histories):
            prefix = self._items(history)
            sources.append([*self.prompt, *prefix, self.eos])
            if targets is None:
                continue
            item = targets[row]
            answer = [*self.code(item - 1, self.width), self.eos]
            labels.append(answer)
            if train_pool is None or len(train_pool) < 2:
                continue
            if rng is None or not self.choose_prompt or not self.verify_prompt:
                raise ValueError("Auxiliary P5 prompts require a seeded sampler and prompt tokens")
            index = bisect_left(train_pool, item)
            if index == len(train_pool) or train_pool[index] != item:
                raise ValueError("P5 training target missing from the train pool")
            choice = rng.random() < 0.5
            count = min(4, len(train_pool) - 1) if choice else 1
            draws = rng.sample(range(len(train_pool) - 1), count)
            candidates = [train_pool[d + (d >= index)] for d in draws]
            if choice:
                candidates.insert(rng.randrange(count + 1), item)
                prompt = self.choose_prompt
                labels.append(answer)
            else:
                positive = rng.randrange(2)
                if positive:
                    candidates = [item]
                prompt = self.verify_prompt
                labels.append([self.digits[positive], self.eos])
            sources.append([*prompt, *prefix, *self.candidates, *self._items(candidates), self.eos])
        source = nn.utils.rnn.pad_sequence(
            [torch.tensor(row, dtype=torch.long) for row in sources],
            batch_first=True, padding_value=self.pad,
        )
        if targets is None:
            return (source,)
        padded = nn.utils.rnn.pad_sequence([torch.tensor(row) for row in labels], batch_first=True, padding_value=-100)
        return source, padded

    def fast_table(self, item_count: int) -> P5FastTable:
        return P5FastTable(self, item_count)


class P5FastTable:
    """Precomputed digit token lookup table for fast Colab batch collation."""

    def __init__(self, tokens: P5Tokens, item_count: int) -> None:
        self.tokens = tokens
        self.item_count = item_count
        self.width = tokens.width
        self.pad = tokens.pad
        self.eos = tokens.eos
        self.digits = np.asarray(tokens.digits, dtype=np.int64)
        self.separator = np.asarray(tokens.separator, dtype=np.int64)
        self.prompt = np.asarray(tokens.prompt, dtype=np.int64)
        self.choose_prompt = np.asarray(tokens.choose_prompt, dtype=np.int64)
        self.verify_prompt = np.asarray(tokens.verify_prompt, dtype=np.int64)
        self.candidates = np.asarray(tokens.candidates, dtype=np.int64)

        if self.width:
            indices = np.arange(item_count, dtype=np.int64)[:, None]
            powers = (10 ** np.arange(self.width - 1, -1, -1, dtype=np.int64))[None, :]
            raw_digits = (indices // powers) % 10
            self.codes = np.zeros((item_count + 1, self.width), dtype=np.int64)
            self.codes[1:] = self.digits[raw_digits]
        else:
            self.codes = np.empty((item_count + 1, 0), dtype=np.int64)

        self.answers = np.empty((item_count + 1, self.width + 1), dtype=np.int64)
        self.answers[:, :self.width] = self.codes
        self.answers[:, self.width] = self.eos

        sep_len = len(self.separator)
        self.sep_len = sep_len
        self.items_with_sep = np.empty((item_count + 1, sep_len + self.width), dtype=np.int64)
        if sep_len:
            self.items_with_sep[:, :sep_len] = self.separator
        self.items_with_sep[:, sep_len:] = self.codes
        self._pool_cache: tuple[int, np.ndarray] | None = None

    def _encode_items(self, items: Sequence[int] | np.ndarray) -> np.ndarray:
        if not len(items):
            return np.empty(0, dtype=np.int64)
        return self.items_with_sep[items].ravel()[self.sep_len:]

    def _pool_positions(self, train_pool: list[int]) -> np.ndarray:
        key = id(train_pool)
        if self._pool_cache is None or self._pool_cache[0] != key:
            lookup = np.full(self.item_count + 1, -1, dtype=np.int64)
            pool_arr = np.asarray(train_pool, dtype=np.int64)
            lookup[pool_arr] = np.arange(len(pool_arr), dtype=np.int64)
            self._pool_cache = (key, lookup)
        return self._pool_cache[1]

    def collate(
        self, histories: Sequence[Sequence[int] | np.ndarray], targets: Sequence[int] | np.ndarray | None = None,
        *, train_pool: list[int] | None = None, rng: random.Random | None = None,
    ) -> tuple[torch.Tensor, ...]:
        prefixes = [self._encode_items(history) for history in histories]
        prompt_len = len(self.prompt)
        if targets is None:
            max_src = max((prompt_len + len(p) + 1 for p in prefixes), default=0)
            source_np = np.full((len(prefixes), max_src), self.pad, dtype=np.int64)
            for row, prefix in enumerate(prefixes):
                end = prompt_len + len(prefix)
                source_np[row, :prompt_len] = self.prompt
                source_np[row, prompt_len:end] = prefix
                source_np[row, end] = self.eos
            return (torch.from_numpy(source_np),)

        use_aux = train_pool is not None and len(train_pool) >= 2
        if use_aux and (rng is None or not len(self.choose_prompt) or not len(self.verify_prompt)):
            raise ValueError("Auxiliary P5 prompts require a seeded sampler and prompt tokens")
        pool_lookup = self._pool_positions(train_pool) if use_aux else None
        pool_len = len(train_pool) if use_aux else 0

        src_rows: list[tuple[np.ndarray, ...]] = []
        lbl_rows: list[np.ndarray] = []
        max_src = 0
        max_lbl = 0

        for row, prefix in enumerate(prefixes):
            item = int(targets[row])
            src_rows.append((self.prompt, prefix))
            answer = self.answers[item]
            lbl_rows.append(answer)
            src_len = prompt_len + len(prefix) + 1
            if src_len > max_src:
                max_src = src_len
            if len(answer) > max_lbl:
                max_lbl = len(answer)

            if not use_aux:
                continue
            index = int(pool_lookup[item]) if 0 <= item <= self.item_count else -1
            if index < 0:
                raise ValueError("P5 training target missing from the train pool")
            choice = rng.random() < 0.5
            count = min(4, pool_len - 1) if choice else 1
            draws = rng.sample(range(pool_len - 1), count)
            candidates = [train_pool[d + (d >= index)] for d in draws]
            if choice:
                candidates.insert(rng.randrange(count + 1), item)
                aux_prompt = self.choose_prompt
                aux_label = answer
            else:
                positive = rng.randrange(2)
                if positive:
                    candidates = [item]
                aux_prompt = self.verify_prompt
                aux_label = np.array([self.digits[positive], self.eos], dtype=np.int64)
            cand_tokens = self._encode_items(candidates)
            src_rows.append((aux_prompt, prefix, self.candidates, cand_tokens))
            lbl_rows.append(aux_label)
            aux_len = len(aux_prompt) + len(prefix) + len(self.candidates) + len(cand_tokens) + 1
            if aux_len > max_src:
                max_src = aux_len
            if len(aux_label) > max_lbl:
                max_lbl = len(aux_label)

        source_np = np.full((len(src_rows), max_src), self.pad, dtype=np.int64)
        labels_np = np.full((len(lbl_rows), max_lbl), -100, dtype=np.int64)
        for out_row, (segments, label) in enumerate(zip(src_rows, lbl_rows)):
            cursor = 0
            for seg in segments:
                next_cursor = cursor + len(seg)
                source_np[out_row, cursor:next_cursor] = seg
                cursor = next_cursor
            source_np[out_row, cursor] = self.eos
            labels_np[out_row, :len(label)] = label
        return torch.from_numpy(source_np), torch.from_numpy(labels_np)


class P5Recommender(nn.Module):
    def __init__(self, backbone: nn.Module, tokens: P5Tokens, item_count: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokens = tokens
        self.item_count = item_count

    @classmethod
    def from_pretrained(cls, model_name: str, revision: str | None, item_count: int) -> P5Recommender:
        tokenizer_type, _, model_type = _transformers()
        backbone = model_type.from_pretrained(model_name, revision=revision)
        resolved_revision = getattr(backbone.config, "_commit_hash", None) or revision
        tokenizer = tokenizer_type.from_pretrained(model_name, revision=resolved_revision)
        tokens = P5Tokens.from_tokenizer(tokenizer, backbone.config, item_count)
        return cls(backbone, tokens, item_count)

    @classmethod
    def from_configuration(cls, configuration: dict, item_count: int) -> P5Recommender:
        _, config_type, model_type = _transformers()
        return cls(
            # Transformers can insert attention defaults in place. Keep the saved
            # configuration intact for the comparison with the best checkpoint.
            model_type(config_type.from_dict(deepcopy(configuration["t5"]))),
            P5Tokens(**configuration["tokens"]),
            item_count,
        )

    def configuration(self) -> dict:
        return {"t5": self.backbone.config.to_dict(), "tokens": asdict(self.tokens)}

    def loss(self, source: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.backbone(
            input_ids=source, attention_mask=source.ne(self.tokens.pad), labels=labels, use_cache=False,
        ).loss

    def _next_log_probabilities(
        self, memory: torch.Tensor, mask: torch.Tensor, prefixes: list[int], width: int,
    ) -> torch.Tensor:
        decoder = torch.tensor(
            [[self.tokens.start, *self.tokens.code(prefix, width)] for prefix in prefixes],
            device=memory.device,
        )
        logits = self.backbone(
            encoder_outputs=(memory.expand(len(prefixes), -1, -1),),
            attention_mask=mask.expand(len(prefixes), -1), decoder_input_ids=decoder, use_cache=False,
        ).logits[:, -1]
        return logits.float().log_softmax(dim=-1)

    def _rank_one(
        self, memory: torch.Tensor, mask: torch.Tensor, top_k: int, beam_size: int,
    ) -> list[tuple[int, float]]:
        prefixes = [0]
        scores = torch.zeros(1, device=memory.device)
        for depth in range(1, self.tokens.width + 1):
            probabilities = self._next_log_probabilities(memory, mask, prefixes, depth - 1)
            arcs = [prefix * 10 + digit for prefix in prefixes for digit in range(10)]
            span = 10 ** (self.tokens.width - depth)
            valid = [
                index for index, arc in enumerate(arcs)
                if arc * span < self.item_count
            ]
            valid_indices = torch.tensor(valid, device=memory.device)
            expanded = (scores[:, None] + probabilities[:, self.tokens.digits]).reshape(-1)
            scores, indices = expanded[valid_indices].topk(min(beam_size, len(valid)))
            prefixes = [arcs[valid[index]] for index in indices.tolist()]
        eos = self._next_log_probabilities(memory, mask, prefixes, self.tokens.width)[:, self.tokens.eos]
        scores, indices = (scores + eos).topk(min(top_k, len(prefixes)))
        return [(prefixes[index] + 1, score) for index, score in zip(indices.tolist(), scores.tolist())]

    def rank(
        self, source: torch.Tensor, top_k: int, beam_size: int,
    ) -> list[list[tuple[int, float]]]:
        mask = source.ne(self.tokens.pad)
        memory = self.backbone.get_encoder()(input_ids=source, attention_mask=mask).last_hidden_state
        return [
            self._rank_one(memory[row:row + 1], mask[row:row + 1], top_k, beam_size)
            for row in range(len(source))
        ]

    @torch.inference_mode()
    def rank_batched(
        self, source: torch.Tensor, top_k: int, beam_size: int,
    ) -> list[list[tuple[int, float]]]:
        """Batched constrained beam search with KV caching for Colab GPUs."""
        if not len(source):
            return []
        device = source.device
        batch_size = len(source)
        mask = source.ne(self.tokens.pad)
        memory = self.backbone.get_encoder()(input_ids=source, attention_mask=mask).last_hidden_state
        prefixes = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        scores = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)
        decoder_input = torch.full((batch_size, 1), self.tokens.start, dtype=torch.long, device=device)
        active_memory = memory
        active_mask = mask
        cache = None
        digit_tokens = torch.tensor(self.tokens.digits, dtype=torch.long, device=device)
        digits_range = torch.arange(10, dtype=torch.long, device=device)
        row_offsets = torch.arange(batch_size, dtype=torch.long, device=device)[:, None]

        for depth in range(1, self.tokens.width + 1):
            beams = prefixes.size(1)
            output = self.backbone(
                encoder_outputs=(active_memory,),
                attention_mask=active_mask,
                decoder_input_ids=decoder_input,
                past_key_values=cache,
                use_cache=True,
            )
            logp = output.logits[:, -1].float().log_softmax(dim=-1)
            digit_logp = logp.index_select(1, digit_tokens).view(batch_size, beams, 10)
            arcs = (prefixes.unsqueeze(-1) * 10 + digits_range).reshape(batch_size, beams * 10)
            span = 10 ** (self.tokens.width - depth)
            valid = (arcs * span) < self.item_count
            expanded = (scores.unsqueeze(-1) + digit_logp).reshape(batch_size, beams * 10)
            expanded.masked_fill_(~valid, -torch.inf)
            next_beams = min(beam_size, int(valid.sum(dim=1).min().item()))
            scores, indices = expanded.topk(next_beams, dim=1)
            prefixes = arcs.gather(1, indices)
            flat_parents = (row_offsets * beams + (indices // 10)).reshape(-1)
            decoder_input = digit_tokens[indices % 10].reshape(-1, 1)
            cache = output.past_key_values
            cache.reorder_cache(flat_parents)
            active_memory = active_memory.index_select(0, flat_parents)
            active_mask = active_mask.index_select(0, flat_parents)

        beams = prefixes.size(1)
        eos_out = self.backbone(
            encoder_outputs=(active_memory,),
            attention_mask=active_mask,
            decoder_input_ids=decoder_input,
            past_key_values=cache,
            use_cache=cache is not None,
        )
        eos_logp = eos_out.logits[:, -1].float().log_softmax(dim=-1)[:, self.tokens.eos].view(batch_size, beams)
        final_scores, final_indices = (scores + eos_logp).topk(min(top_k, beams), dim=1)
        final_items = (prefixes.gather(1, final_indices) + 1).tolist()
        final_scores_list = final_scores.tolist()
        return [
            list(zip(items_row, scores_row))
            for items_row, scores_row in zip(final_items, final_scores_list)
        ]
