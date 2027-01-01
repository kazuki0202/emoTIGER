"""Run Music4All experiments from the project root."""

import argparse
import json
from pathlib import Path

from script.common import load_environment
from script.settings import BACKENDS, MODELS, SOURCES, load_plan, selection

CATALOGUES = (*BACKENDS, "metadata-flant5xl", "metadata-openai")


def catalogue_options(sub):
    sub.add_argument("--summary", choices=SOURCES, help="要約モデル（既定は qwen）")
    sub.add_argument("--embedding", choices=BACKENDS, help="埋め込みモデル（既定は flant5xl）")


def config_option(sub):
    sub.add_argument("-c", "--config", metavar="YAML", default=argparse.SUPPRESS,
                     help="実験設定の YAML パス、または config/model 内のファイル名")


def positive_jobs(value):
    jobs = int(value)
    if jobs < 1:
        raise argparse.ArgumentTypeError("並列実行数は1以上で指定してください")
    return jobs


def parser():
    cli = argparse.ArgumentParser(description="Music4All の次曲推薦")
    config_option(cli)
    cli.set_defaults(config=None)
    commands = cli.add_subparsers(dest="command", required=True, metavar="command")
    prepare = commands.add_parser("prepare", help="履歴集約と共通時刻分割")
    config_option(prepare)
    for command, description in (
        ("run", "学習・予測・評価を続けて実行"),
        ("train", "学習と validation によるモデル選択"),
        ("predict", "先行1曲以上の test 全件を最良モデルで予測"),
        ("evaluate", "必要なら予測を作り、Recall と NDCG を集計"),
        ("check", "設定・分割・カタログを学習前に確認"),
    ):
        sub = commands.add_parser(command, help=description)
        config_option(sub)
        sub.add_argument("model", choices=(*MODELS, "all"), nargs="?")
        sub.add_argument("--name", help="出力を分ける実験名")
        sub.add_argument("-o", "--output", "--output-dir", type=Path, metavar="DIR",
                         help="結果の保存先（既定は output/recommendations 配下）")
        if command in ("run", "evaluate", "check"):
            sub.add_argument("-j", "--jobs", "--njobs", type=positive_jobs, default=1,
                             help="TIGER の sweep で同時に実行する条件数（既定は1）")
        sub.add_argument("--colab", action="store_true",
                         help="Colab の GPU 向けに TF32 と高速バッチ推論・前処理を有効化")
        catalogue_options(sub)
        sub.add_argument("--ids", choices=CATALOGUES, help="Semantic ID の種類")
        sub.add_argument("--semantic-ids", metavar="JSONL", help="使用する Semantic ID のファイル")
        if command != "train":
            sub.add_argument("--min-history", type=int, help="test 集計時の最低先行曲数。予測は常に先行1曲から")
    ids = commands.add_parser("ids", help="埋め込みを再利用または生成し、Semantic ID を作成")
    config_option(ids)
    catalogue_options(ids)
    ids.add_argument("ids", choices=CATALOGUES, nargs="?")
    summary = commands.add_parser("summarize", help="手元の音源・歌詞から未作成の感情要約を生成")
    config_option(summary)
    summary.add_argument("folder", help="audios と lyrics があるフォルダ")
    summary.add_argument("--summary", choices=SOURCES)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        load_environment()
        plan = load_plan(args)
        if args.command == "prepare":
            from script.history import prepare
            result = prepare(path=plan.split_path, cfg=plan.sections["experiment"])
            result["max_history"] = plan.sections["experiment"]["max_history"]
            result["split"] = str(plan.split_path)
        elif args.command == "ids":
            from script.semantic_ids import build_ids
            result = build_ids(plan)
        elif args.command == "summarize":
            from script.summary import summarize
            result = summarize(args.folder, plan)
        else:
            from script.experiment import run
            result = run(args.command, plan, output=args.output, jobs=getattr(args, "jobs", 1))
    except FloatingPointError as error:
        cli.exit(1, f"{cli.prog}: {error}\n")
    except (FileNotFoundError, ValueError) as error:
        cli.error(str(error))
    if args.command in ("run", "evaluate") and plan.variants:
        from script.sweep import print_comparison
        print_comparison(result)
        if result["failed"]:
            cli.exit(1, f'{result["failed"]} 条件で失敗しました。各条件の run.log を確認してください。\n')
    elif args.command in ("run", "evaluate") and len(result) > 1:
        columns = [key for key in next(iter(result.values())) if key in ("users", "queries") or "@" in key]
        widths = {key: max(12, len(key) + 2) for key in columns}
        print(f"{'model':20}" + "".join(f"{key:>{widths[key]}}" for key in columns))
        for model, row in result.items():
            values = [str(row[k]) if k in ("users", "queries") else f"{row[k]:.6f}" for k in columns]
            print(f"{model:20}" + "".join(f"{value:>{widths[key]}}" for key, value in zip(columns, values)))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
