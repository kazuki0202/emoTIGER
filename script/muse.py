"""Match MUSE emotion annotations to Music4All with unambiguous Spotify IDs."""

import csv
from collections import defaultdict

import numpy as np

from .common import DATA, RAW, atomic, digest

DEFAULT_MUSE = DATA / "emoeval" / "muse_dataset.csv"
MUSE_DIMENSIONS = ("valence_tags", "arousal_tags", "dominance_tags")


def _read_rows(path, delimiter, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        rows = list(reader)
    seen = set()
    for row in rows:
        track_id = (row.get("id") or "").strip()
        if not track_id or track_id in seen:
            raise ValueError(f"Duplicate or empty track id '{track_id}' in {path}")
        row["id"] = track_id
        seen.add(track_id)
    return rows


def load_muse(path=DEFAULT_MUSE, raw_dir=RAW):
    muse = _read_rows(path, ",", ("id", "track", "artist", "spotify_id", *MUSE_DIMENSIONS))
    metadata_path = raw_dir / "id_metadata.csv"
    information_path = raw_dir / "id_information.csv"
    metadata = _read_rows(metadata_path, "\t", ("id", "spotify_id"))
    information = _read_rows(information_path, "\t", ("id", "artist", "song"))
    music4all = {row["id"]: row for row in information}
    muse_by_spotify = defaultdict(list)
    catalogue_by_spotify = defaultdict(list)
    for row in muse:
        spotify_id = (row.get("spotify_id") or "").strip()
        if spotify_id:
            muse_by_spotify[spotify_id].append(row)
    for row in metadata:
        spotify_id = (row.get("spotify_id") or "").strip()
        if row["id"] in music4all and spotify_id:
            catalogue_by_spotify[spotify_id].append(row)

    shared = sorted(muse_by_spotify.keys() & catalogue_by_spotify.keys())
    matches = []
    for spotify_id in shared:
        muse_rows = muse_by_spotify[spotify_id]
        catalogue_rows = catalogue_by_spotify[spotify_id]
        if len(muse_rows) != 1 or len(catalogue_rows) != 1:
            continue
        annotation = muse_rows[0]
        track_id = catalogue_rows[0]["id"]
        song = music4all[track_id]
        matches.append({
            "track_id": track_id,
            "spotify_id": spotify_id,
            "muse_id": annotation["id"],
            "music4all_artist": song["artist"],
            "music4all_song": song["song"],
            "muse_artist": annotation["artist"],
            "muse_track": annotation["track"],
            **{dimension: float(annotation[dimension]) for dimension in MUSE_DIMENSIONS},
        })
    matches.sort(key=lambda row: row["track_id"])
    if len(matches) < 2:
        raise ValueError("Fewer than two unambiguous Spotify ID matches between MUSE and Music4All")
    tracks = [row["track_id"] for row in matches]
    matrix = np.asarray([[row[dim] for dim in MUSE_DIMENSIONS] for row in matches], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite MUSE emotion values in {path}")
    info = {
        "target": "muse",
        "file": str(path),
        "sha256": digest(path),
        "mode": "one_to_one_spotify_id",
        "dimensions": list(MUSE_DIMENSIONS),
        "raw_rows": len(muse),
        "music4all_rows": len(information),
        "muse_rows_without_spotify_id": sum(not (row.get("spotify_id") or "").strip() for row in muse),
        "shared_spotify_ids": len(shared),
        "ambiguous_spotify_ids_excluded": len(shared) - len(matches),
        "ambiguous_muse_spotify_ids": sum(len(muse_by_spotify[key]) > 1 for key in shared),
        "ambiguous_music4all_spotify_ids": sum(len(catalogue_by_spotify[key]) > 1 for key in shared),
        "matched_rows": len(matches),
        "retained_rows": len(matches),
        "music4all_metadata_sha256": digest(metadata_path),
        "music4all_information_sha256": digest(information_path),
    }
    return tracks, list(MUSE_DIMENSIONS), matrix, info, matches


def save_muse_matches(output_dir, matches):
    with atomic(output_dir / "matched_tracks.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)
