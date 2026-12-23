"""Generate missing joint emotion summaries with an OpenAI-compatible audio server."""

import base64
import json
import os
from pathlib import Path

from .common import PROMPTS, records
from .history import catalogue


def summarize(folder, plan):
    media = Path(folder)
    output = plan.summary_file
    tracks = catalogue()
    done = {row["track_id"] for row in records(output) if row["context_text"].strip()} if output.exists() else set()
    missing = [track for track in tracks if track not in done]
    if not missing:
        return {"existing": len(done), "created": 0}
    url = os.environ.get("SUMMARY_BASE_URL")
    if not url:
        raise ValueError("Set SUMMARY_BASE_URL for your audio server")
    from openai import OpenAI

    prompt = (PROMPTS / "emotion.txt").read_text(encoding="utf-8").strip()
    settings = plan.sections["summarize"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with OpenAI(base_url=url, api_key=os.environ.get("SUMMARY_API_KEY", "local"),
                timeout=settings["timeout_seconds"], max_retries=0) as client:
        with output.open("a", encoding="utf-8", newline="\n") as stream:
            for track in missing:
                if not track.isalnum():
                    raise ValueError("Invalid Music4All track ID")
                audio = (media / "audios" / f"{track}.mp3").read_bytes()
                lyrics = (media / "lyrics" / f"{track}.txt").read_text(encoding="utf-8-sig")
                content = [{"type": "input_audio", "input_audio": {
                    "format": "mp3", "data": base64.b64encode(audio).decode("ascii")}},
                    {"type": "text", "text": prompt.format(lyrics=lyrics)}]
                response = client.chat.completions.create(
                    model=settings["models"][plan.source], modalities=["text"],
                    messages=[{"role": "user", "content": content}],
                )
                text = response.choices[0].message.content
                if not text or not text.strip():
                    raise ValueError(f"Empty summary for {track}")
                stream.write(json.dumps({"track_id": track, "context_text": text.strip()},
                                        ensure_ascii=False) + "\n")
                stream.flush()
    return {"existing": len(done), "created": len(missing)}
