"""One catalogue and one chronological split shared by all recommenders."""

import csv
import json
from dataclasses import dataclass, fields
from datetime import datetime, timezone

import numpy as np

from .common import RAW, SPLIT, atomic, config, digest, save_json


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def catalogue(folder=RAW):
    with (folder / "id_information.csv").open(encoding="utf-8-sig", newline="") as stream:
        ids = sorted(row["id"].strip() for row in csv.DictReader(stream, delimiter="\t"))
    if not ids or not ids[0] or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated track ID in id_information.csv")
    return ids


def read_plays(path, tracks):
    users = {}
    # 0 is reserved for padding in the recommendation models.
    index = {track: i for i, track in enumerate(tracks, 1)}

    def rows(stream):
        delimiter = "\t" if "\t" in stream.readline() else ","
        stream.seek(0)
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader)
        u, s, t = (header.index(field) for field in ("user", "song", "timestamp"))
        for row in reader:
            if not row:
                continue
            user, song = row[u].strip(), row[s].strip()
            if not user or not song:
                raise ValueError(f"Missing user or song at line {reader.line_num}")
            yield users.setdefault(user, len(users)), index.get(song, 0), timestamp(row[t])

    with path.open(encoding="utf-8-sig", newline="") as stream:
        events = np.fromiter(rows(stream), dtype=[("user", "i4"), ("item", "i4"), ("time", "f8")])
    if not len(events):
        raise ValueError("Empty listening history")
    # Stable sort preserves the input order of simultaneous plays.
    return np.asarray(list(users)), events[np.lexsort((events["time"], events["user"]))]


def collapse(events, minutes):
    """Assign sessions on the raw clock, then keep the first play of each run."""
    start = np.r_[True, (np.diff(events["user"]) != 0) | (np.diff(events["time"]) >= minutes * 60)]
    keep = start | np.r_[True, np.diff(events["item"]) != 0]
    sessions = np.cumsum(start, dtype=np.int32)
    # Unknown songs can bridge two known plays. Only discard them after sessionization.
    known = keep & (events["item"] != 0)
    return events[known], sessions[known], int(keep.sum()), int((keep & ~known).sum())


@dataclass
class Split:
    tracks: np.ndarray
    users: np.ndarray
    user: np.ndarray
    item: np.ndarray
    time: np.ndarray
    session: np.ndarray
    left: np.ndarray
    right: np.ndarray
    period: np.ndarray
    settings: dict

    @classmethod
    def build(cls, tracks, users, events, sessions, settings):
        times = events["time"]
        starts = [timestamp(settings[key]) for key in ("validation_start", "test_start")]
        if starts[0] >= starts[1]:
            raise ValueError("validation_start must precede test_start")
        period = np.searchsorted(starts, times, side="right").astype(np.int8)
        positions = np.arange(len(times), dtype=np.int32)
        new_session = np.r_[True, np.diff(sessions) != 0]
        # [left, right) excludes every play tied with the target timestamp.
        left = np.maximum.accumulate(np.where(new_session, positions, 0))
        right = np.maximum.accumulate(np.where(new_session | np.r_[True, np.diff(times) != 0], positions, 0))
        return cls(np.asarray(tracks), users, events["user"], events["item"], times,
                   sessions, left, right, period, settings)

    def targets(self, split, minimum=1):
        if minimum < 1:
            raise ValueError("Minimum history must be at least 1")
        if split == "train":
            return np.flatnonzero((self.period == 0) & (self.right > self.left))
        if split == "validation":
            return np.flatnonzero((self.period == 1) & (self.right > self.left))
        if split != "test":
            raise ValueError(f"Unknown split: {split}")
        # Apply the test threshold before truncating the model input window.
        return np.flatnonzero((self.period == 2) & (self.right - self.left >= minimum))

    def history(self, pos):
        end = self.right[pos]
        return self.item[max(self.left[pos], end - self.settings["max_history"]):end].tolist()

    def save(self, path):
        with atomic(path, binary=True) as stream:
            arrays = {**vars(self), "settings": json.dumps(self.settings)}
            np.savez_compressed(stream, **arrays)

    @classmethod
    def load(cls, path=SPLIT, cfg=None):
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"]))
            expected = split_settings(cfg or config("experiment"))
            if any(settings[k] != v for k, v in expected.items() if k != "max_history"):
                raise ValueError("Split settings changed. Run python main.py prepare")
            settings["max_history"] = expected["max_history"]
            return cls(**{field.name: data[field.name] for field in fields(cls)
                          if field.name != "settings"}, settings=settings)


def split_settings(cfg):
    return {key: cfg[key] for key in ("validation_start", "test_start", "session_minutes", "max_history")}


def prepare(folder=RAW, path=SPLIT, cfg=None):
    settings = split_settings(cfg or config("experiment"))
    # A window override must not change the shared archive or invalidate other runs.
    if cfg is not None:
        settings["max_history"] = config("experiment")["max_history"]
    if settings["session_minutes"] <= 0 or settings["max_history"] < 1:
        raise ValueError("Invalid session duration or history length")
    source = folder / "listening_history.csv"
    settings["history_sha256"] = digest(source)
    settings["catalogue_sha256"] = digest(folder / "id_information.csv")
    tracks = catalogue(folder)
    users, raw = read_plays(source, tracks)
    events, sessions, collapsed, unknown = collapse(raw, settings["session_minutes"])
    if not len(events):
        raise ValueError("No tracks match the Music4All catalogue")
    split = Split.build(tracks, users, events, sessions, settings)
    counts = {name: len(split.targets(name)) for name in ("train", "validation", "test")}
    if not all(counts.values()):
        raise ValueError(f"Empty split. Check history and cutoffs {counts}")
    report = {**settings, "tracks": len(tracks), "users": len(users), "raw_events": len(raw),
              "collapsed_events": collapsed, "unknown_events": unknown, "examples": counts}
    split.save(path)
    save_json(path.with_suffix(".json"), report)
    return report
