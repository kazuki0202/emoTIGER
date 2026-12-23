"""Track descriptions for the metadata comparison."""

import csv
import re
import unicodedata
from pathlib import Path

METADATA_FIELDS = ("artist", "title", "genre", "decade", "language")
_LABELS = {
    "artist": "Artist",
    "title": "Track title",
    "genre": "Genres",
    "decade": "Release decade",
    "language": "Lyrics language",
}
_SOURCES = {
    "id_information.csv": {"artist": "artist", "title": "song"},
    "id_genres.csv": {"genre": "genres"},
    "id_metadata.csv": {"decade": "release"},
    "id_lang.csv": {"language": "lang"},
}
_RELEASE = re.compile(r"([1-2][0-9]{3})(?:-[0-9]{2}(?:-[0-9]{2})?)?")


def _field_value(field: str, raw: str) -> str:
    value = " ".join(unicodedata.normalize("NFC", raw).split())
    if field == "decade":
        match = _RELEASE.fullmatch(value)
        return f"{int(match[1]) // 10 * 10}s" if match else ""
    if field == "genre":
        tags = (genre.strip() for genre in value.casefold().split(","))
        return ", ".join(dict.fromkeys(genre for genre in tags if genre))
    if field == "language":
        value = value.lower()
        return "instrumental" if value == "intrumental" else value
    return value


def _read_metadata(
    path: Path, columns: dict[str, str], catalogue: set[str],
) -> dict[str, dict[str, str]]:
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"id", *columns.values()}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing metadata columns in {path}: {', '.join(sorted(missing))}")
        for row in reader:
            track = (row["id"] or "").strip()
            if track not in catalogue:
                continue
            if track in result:
                raise ValueError(f"Duplicate track ID in {path}: {track}")
            result[track] = {
                field: _field_value(field, row[column] or "") for field, column in columns.items()
            }
    return result


def descriptions(folder, tracks):
    wanted = set(tracks)
    tables = [_read_metadata(folder / filename, columns, wanted)
              for filename, columns in _SOURCES.items()]
    for track in tracks:
        fields = {}
        for table in tables:
            fields.update(table.get(track, {}))
        text = "\n".join(f"{_LABELS[key]}: {fields.get(key) or 'unknown'}" for key in METADATA_FIELDS)
        yield {"track_id": track, "context_text": text}
