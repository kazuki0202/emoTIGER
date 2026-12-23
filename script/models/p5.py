"""P5's sequential recommendation task with a pretrained T5 backbone."""

from __future__ import annotations

import random
from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Sequence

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
