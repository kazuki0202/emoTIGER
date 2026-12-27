"""Build an offline learning-curve viewer from saved experiment results."""

import argparse
import json
import math
import re
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "output" / "recommendations"
EPOCH = re.compile(r"Epoch (\d+)/\d+\s+validation_loss=([\d.eE+-]+)\s+best_epoch=(\d+)")


def read_run(folder):
    """Merge older sweep logs with the more precise values from training.json."""
    points = {}
    best = None
    log = folder / "run.log"
    summary = folder / "training.json"
    if log.is_file() and not log.is_symlink():
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                match = EPOCH.search(line)
                if match:
                    epoch, value, best = match.groups()
                    if epoch == "1":
                        points.clear()
                    points[int(epoch)] = {"epoch": int(epoch), "validation_loss": float(value)}
                    best = int(best)
    if summary.is_file() and not summary.is_symlink():
        data = json.loads(summary.read_text(encoding="utf-8-sig"))
        best, last = data["best_epoch"], data["epochs"]
        points = {n: row for n, row in points.items() if n <= last}
        for row in data.get("history", []):
            points[row["epoch"]] = row
        for n, value in ((best, data["best_loss"]), (last, data["validation_loss"])):
            points.setdefault(n, {"epoch": n})["validation_loss"] = value
    if not points:
        return None
    rows = [points[n] for n in sorted(points)]
    for row in rows:
        if (type(row["epoch"]) is not int or row["epoch"] < 1
                or not math.isfinite(row["validation_loss"])
                or not math.isfinite(row.get("train_loss", 0))):
            raise ValueError(f"損失またはエポックが不正です。{folder}")
    return {"best": best, "rows": rows}


def collect(source):
    if source.is_file() and source.name in ("training.json", "run.log"):
        folders = [source.parent]
    elif source.is_dir():
        folders = sorted({path.parent for name in ("training.json", "run.log")
                          for path in source.rglob(name)})
    else:
        raise ValueError(f"実験フォルダ、training.json または run.log を指定してください。{source}")
    runs = {}
    for folder in folders:
        run = read_run(folder)
        if run:
            label = folder.relative_to(RESULTS) if folder.is_relative_to(RESULTS) else folder
            runs[label.as_posix()] = run
    if not runs:
        raise ValueError(f"完了したエポックの記録がありません。{source}")
    return runs


def render(runs):
    template = (ROOT / "script" / "learning_curve.html").read_text(encoding="utf-8")
    payload = json.dumps(runs, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__RUNS__", payload)


def main():
    parser = argparse.ArgumentParser(description="学習結果を読み込み、学習曲線を HTML に保存します。")
    parser.add_argument("source", type=Path, help="実験名、結果フォルダ、training.json または run.log")
    parser.add_argument("-o", "--output", type=Path, help="保存先（既定は指定先の learning_curve.html）")
    parser.add_argument("--open", action="store_true", help="保存後にブラウザで開く")
    args = parser.parse_args()
    source = args.source
    if not source.exists():
        source = RESULTS / source
    source = source.absolute()
    folder = source if source.is_dir() else source.parent
    output = args.output or folder / "learning_curve.html"
    if output.suffix.lower() != ".html" or output.is_symlink():
        parser.error("保存先には .html ファイルを指定してください。")
    try:
        runs = collect(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render(runs), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"学習曲線を作成できませんでした。{exc}")
    print(f"{len(runs)} 件の学習結果を保存しました。 {output.resolve()}")
    if args.open:
        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
