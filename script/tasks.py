"""Adapt one shared next-track example to each model's input and loss."""

import random
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from .models import tiger
from .models.baselines import ItemRanker, SASRecNegatives, collate_ids, session_batches
from .models.p5 import P5Recommender


def groups(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def buffered_order(positions, size, rng):
    """Shuffle TIGER training targets using the original streaming sampler."""
    if size <= 1:
        yield from positions
        return
    buffer = list(positions[:size])
    for pos in positions[size:]:
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = pos
    while buffer:
        yield buffer.pop(rng.randrange(len(buffer)))


class Task:
    def __init__(self, method, cfg, split, catalog, device, p5_config=None, *, colab=False):
        self.method = method
        self.cfg = cfg
        self.split = split
        self.catalog = catalog
        self.device = device
        self.colab = colab
        self._pin = colab and device.type == "cuda"
        self.tracks = split.tracks.tolist()
        self.ids = list(range(len(self.tracks) + 1))
        n = len(self.tracks)
        if method == "tiger":
            self.tokens = np.zeros((n + 1, catalog.hierarchies), dtype=np.int64)
            self.tokens[1:] = [catalog.encode_track(track) for track in self.tracks]
            self.model = tiger.TigerModel(tiger.TigerConfig(
                vocab_size=catalog.vocab_size,
                max_source_tokens=cfg["max_history"] * catalog.hierarchies,
                max_target_tokens=catalog.hierarchies + 1, **cfg["architecture"],
            ))
        elif method == "p5":
            # Match the original seeded permutation of fixed-width item labels.
            order = self.ids[1:]
            random.Random(cfg["seed"]).shuffle(order)
            for label, item in enumerate(order, 1):
                self.ids[item] = label
            self.tracks = [self.tracks[item - 1] for item in order]
            if p5_config is None:
                self.model = P5Recommender.from_pretrained(cfg["model"], cfg["revision"], n)
            else:
                self.model = P5Recommender.from_configuration(p5_config, n)
            if colab:
                id_array = np.asarray(self.ids, dtype=np.int64)
                self.p5_mapped_items = id_array[split.item]
                self.p5_fast = self.model.tokens.fast_table(n)
        else:
            self.model = ItemRanker(method, n, cfg["max_history"], **cfg["architecture"])
        self.model.to(device)

    def _to_device(self, tensor):
        if self._pin and tensor.device.type == "cpu":
            tensor = tensor.pin_memory()
        return tensor.to(self.device, non_blocking=self._pin)

    def _vram_gb(self):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        return torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)

    def _p5_slices(self, positions):
        ends = self.split.right[positions]
        starts = np.maximum(self.split.left[positions], ends - self.cfg["max_history"])
        histories = [self.p5_mapped_items[s:e] for s, e in zip(starts.tolist(), ends.tolist())]
        return histories, self.p5_mapped_items[positions]

    def prepare_training(self):
        split = self.split
        self.train = split.targets("train")
        self.validation = split.targets("validation")
        if self.method == "tiger":
            self.train = self.train[:self.cfg["max_examples"]]
            return
        train = split.period == 0
        self.pool = sorted(self.ids[item] for item in np.unique(split.item[train]))
        if self.method == "p5":
            return
        if len(self.pool) < 2:
            raise ValueError("Negative sampling requires at least two training items")
        if self.method == "sasrec":
            profiles = defaultdict(set)
            for user, item in zip(split.user[train].tolist(), split.item[train].tolist()):
                profiles[user].add(item)
            self.sampler = SASRecNegatives(self.pool, profiles)
        else:
            self.gru_pool = torch.tensor(self.pool, device=self.device)

    def _examples(self, positions):
        for pos in positions:
            history = [self.ids[i] for i in self.split.history(pos)]
            yield history, self.ids[self.split.item[pos]], int(self.split.user[pos])

    def tiger_source(self, positions):
        """Gather strictly earlier tracks, truncate on the left and pad on the right."""
        end = self.split.right[positions]
        start = np.maximum(self.split.left[positions], end - self.cfg["max_history"])
        indices = start[:, None] + np.arange((end - start).max())
        valid = indices < end[:, None]
        items = np.where(valid, self.split.item[np.where(valid, indices, 0)], 0)
        tokens = self.tokens[items].reshape(len(positions), -1)
        return self._to_device(torch.from_numpy(tokens) if self._pin else
                               torch.from_numpy(tokens).to(self.device, non_blocking=True))

    def _validation_batch_size(self):
        size = self.cfg["batch_size"]
        if not self.colab:
            return size
        vram = self._vram_gb()
        if self.method == "tiger":
            return max(size, 2048 if vram >= 20 else 1024)
        if self.method == "p5":
            return max(size, 256 if vram >= 20 else 128)
        return max(size, 512)

    def batches(self, training, rng):
        size = self.cfg["batch_size"] if training else self._validation_batch_size()
        if training and self.method == "gru4rec":
            yield from session_batches(self.split, self.train, size, rng)
            return
        positions = self.validation
        if training and self.method == "tiger":
            order = buffered_order(self.train, self.cfg["shuffle_buffer"], rng)
            positions = np.fromiter(order, dtype=self.train.dtype, count=len(self.train))
        elif training:
            positions = self.train.copy()
            np.random.default_rng(rng.getrandbits(64)).shuffle(positions)
        vectorized = self.method == "tiger" or (self.colab and self.method == "p5")
        for group in groups(positions, size):
            yield group if vectorized else list(self._examples(group))

    def loss(self, batch, training, rng, hidden):
        model = self.model
        if self.method == "tiger":
            source = self.tiger_source(batch)
            target = np.empty((len(batch), self.catalog.hierarchies + 2), dtype=np.int64)
            target[:, 0], target[:, -1] = tiger.BOS_TOKEN, tiger.EOS_TOKEN
            target[:, 1:-1] = self.tokens[self.split.item[batch]]
            tokens = (self._to_device(torch.from_numpy(target)) if self._pin else
                      torch.from_numpy(target).to(self.device, non_blocking=True))
            logits = model(source, tokens[:, :-1])
            return F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].flatten()), None
        if self.method == "p5" and self.colab and not isinstance(batch[0], tuple):
            histories, targets = self._p5_slices(batch)
            tensors = self.p5_fast.collate(histories, targets,
                                           train_pool=self.pool if training else None, rng=rng)
            return model.loss(*(self._to_device(t) for t in tensors)), None
        histories, targets, users = zip(*batch)
        if self.method == "p5":
            collate_fn = self.p5_fast.collate if self.colab else model.tokens.collate
            tensors = collate_fn(histories, targets,
                                 train_pool=self.pool if training else None, rng=rng)
            return model.loss(*(self._to_device(t) for t in tensors)), None
        source, labels = (self._to_device(t) for t in collate_ids(histories, targets))
        if not training:
            scores = model.all_scores(model.encode(source))
            return F.cross_entropy(scores, labels - 1), None
        if self.method == "sasrec":
            negatives = self._to_device(self.sampler.draw(users, self.cfg["negatives"], rng))
            return model.sasrec_loss(model.encode(source), labels, negatives), None
        # GRU batches provide parent rows instead of user indices.
        states, hidden = model.session_step(source, users, hidden)
        return model.gru4rec_loss(states, labels, self.gru_pool), hidden

    @torch.inference_mode()
    def rank(self, positions):
        self.model.eval()
        k = max(self.cfg["ks"])
        if self.method == "tiger":
            width = self.cfg["beam_size"]
            if self.colab:
                vram = self._vram_gb()
                budget = 32768 if vram >= 20 else (16384 if vram > 0 else 8192)
                size = max(self.cfg["batch_size"], max(1, budget // width))
            else:
                size = min(self.cfg["batch_size"], max(1, 4096 // width))
            print(f"Predicting {len(positions)} queries, batch_size={size}, beam_size={width}", flush=True)
            start = last = time.monotonic()
            search = tiger.BeamSearch(self.catalog, self.device)
            count = 0
            for group in groups(positions, size):
                yield from search.rank(self.model, self.tiger_source(group), width, k)
                count += len(group)
                now = time.monotonic()
                if now - last >= 60 or count == len(positions):
                    print(f"Predicted {count}/{len(positions)}  seconds={now-start:.1f}  "
                          f"queries/s={count / max(now-start, 1e-6):.1f}", flush=True)
                    last = now
            return
        if self.method == "p5" and self.colab:
            width = self.cfg["beam_size"]
            vram = self._vram_gb()
            budget = 8192 if vram >= 20 else (4096 if vram > 0 else 2048)
            size = max(self.cfg["batch_size"], max(1, budget // width))
            print(f"Predicting {len(positions)} queries, batch_size={size}, beam_size={width}", flush=True)
            start = last = time.monotonic()
            count = 0
            for group in groups(positions, size):
                histories, _ = self._p5_slices(group)
                source, = self.p5_fast.collate(histories)
                ranked = self.model.rank_batched(self._to_device(source), k, width)
                for row in ranked:
                    yield [self.tracks[item - 1] for item, _ in row]
                count += len(group)
                now = time.monotonic()
                if now - last >= 60 or count == len(positions):
                    print(f"Predicted {count}/{len(positions)}  seconds={now-start:.1f}  "
                          f"queries/s={count / max(now-start, 1e-6):.1f}", flush=True)
                    last = now
            return
        for group in groups(positions, self.cfg["batch_size"]):
            histories = [history for history, _, _ in self._examples(group)]
            if self.method == "p5":
                source, = self.model.tokens.collate(histories)
                ranked = self.model.rank(source.to(self.device), k, self.cfg["beam_size"])
            else:
                source, = collate_ids(histories)
                ranked = self.model.rank(self._to_device(source), k)
            for row in ranked:
                yield [self.tracks[item - 1] for item, _ in row]
