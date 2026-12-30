"""Validate Semantic ID hierarchy against emotion vectors (Valence-Energy or GEMS-9)."""

import argparse
from pathlib import Path

from script.common import OUTPUT, records
from script.emotion_distance import adjust_sharing_pvalues
from script.emoeval import (
    DEFAULT_GEMS,
    discover_catalogues,
    evaluate_catalogue,
    load_gems,
    load_valence_energy,
    save_emoeval_outputs,
)
from script.settings import BACKENDS, SOURCES
from script.muse import DEFAULT_MUSE, load_muse, save_muse_matches


def parser():
    cli = argparse.ArgumentParser(
        description="感情ベクトル（Valence-Energy 2次元 または GEMS 9次元）で Semantic ID の階層妥当性を検証します。"
    )
    cli.add_argument("--target", choices=("gems", "valence-energy", "muse"), default="gems",
                     help="感情空間: gems=GEMS 9次元（既定）, valence-energy=Spotify 2次元, muse=MUSE VAD 3次元")
    cli.add_argument("--muse", type=Path, default=DEFAULT_MUSE,
                     help="MUSE CSV のパス（既定は data/emoeval/muse_dataset.csv）")
    cli.add_argument("--muse-matched", action="store_true",
                     help="Valence-Energy の評価を MUSE と一対一に対応する曲に限定")
    cli.add_argument("--permutations", type=int, default=999,
                     help="MUSE / Valence-Energy の曲単位シャッフル検定回数（既定は999、0で省略）")
    cli.add_argument("--summary", choices=(*SOURCES, "metadata"),
                     help="要約モデル（省略時は qwen）")
    cli.add_argument("--embedding", choices=BACKENDS,
                     help="埋め込みモデル（省略時は利用可能な flant5xl と openai を両方比較）")
    cli.add_argument("--all", action="store_true",
                     help="output/semantic_ids 配下の作成済み Semantic ID をすべて比較")
    cli.add_argument("--semantic-ids", nargs="+", metavar="JSONL",
                     help="直接評価する Semantic ID の JSONL ファイル（複数指定可）")
    cli.add_argument("--gems", type=Path, default=DEFAULT_GEMS,
                     help="GEMS または任意の感情 TSV のパス（既定は data/emoeval/id_gems.tsv）")
    cli.add_argument("--mode", choices=("aligned", "first509", "raw"), default="aligned",
                     help="GEMS の読み込み方式: aligned=行ずれ自動補正（既定）, first509=先頭ずれなし部分のみ, raw=無補正")
    cli.add_argument("--boundary-margin", type=int, default=15,
                     help="aligned 時に欠損推定位置の前後で除外する安全マージン行数（既定は15）")
    cli.add_argument("--levels", type=int,
                     help="評価する量子化階層数（省略時はメタデータから自動判定、標準3）")
    cli.add_argument("--sample-pairs", type=int, default=100000,
                     help="非二乗ユークリッド距離の分布推定に使う各階層の最大標本ペア数（既定は100000）")
    cli.add_argument("--seed", type=int, default=42, help="標本ペア抽出の乱数シード（既定は42）")
    cli.add_argument("-o", "--output", type=Path,
                     help="集計結果の保存先フォルダ（既定は output/emoeval/<target_or_mode>）")
    return cli


def print_report(target_info, results):
    dims_txt = ",".join(target_info["dimensions"])
    print(f"Target: {target_info['file']}  mode={target_info['mode']}  dims=[{dims_txt}]  "
          f"tracks={target_info['retained_rows']:,}/{target_info['raw_rows']:,}")
    if target_info.get("shift_detected"):
        if target_info.get("alignment_applied"):
            omitted = ", ".join(target_info["estimated_omitted_track_ids"])
            print(f"  ※ 510行目以降の2曲欠損による曲IDの行ずれを検出し補正しました "
                  f"(推定欠損曲: {omitted}, 境界除外: {target_info['excluded_boundary_rows']}曲)")
        elif target_info["mode"] == "raw":
            print("  ※ 注意: 510行目以降に2曲欠損による曲IDの行ずれがありますが、--mode raw のため無補正で集計しています")

    for label, report in results.items():
        mono = report["monotonicity"]
        var_map = {r["level"]: r for r in report["variance_explained_by_level"]}
        print(f"\n=== {label} (matched={report['matched_tracks']:,}, levels={report['hierarchy_levels']}) ===")
        header = (f"{'depth':>5}  {'pairs':>13}  {'RMS_L2':>8}  {'RMS_L2(z)':>9}  "
                  f"{'短縮率':>7}  {'Mean_L2':>8}  {'Median':>8}  {'CosSim(z)':>9}  {'Clusters':>8}  {'Adj_R2':>8}")
        print(header)
        for row in report["by_exact_shared_depth"]:
            d = row["shared_depth"]
            dist = row["l2_distribution"] or {}
            lvl = var_map.get(d, {})
            rms = "-" if row["rms_l2"] is None else f"{row['rms_l2']:.4f}"
            rmsz = "-" if row["rms_l2_z"] is None else f"{row['rms_l2_z']:.4f}"
            red = "-" if row["rms_l2_reduction_pct"] is None else f"{row['rms_l2_reduction_pct']:+.2f}%"
            ml2 = "-" if "mean_l2" not in dist else f"{dist['mean_l2']:.4f}"
            med = "-" if "median_l2" not in dist else f"{dist['median_l2']:.4f}"
            cosz = "-" if row["cosine_similarity_z"] is None else f"{row['cosine_similarity_z']:.4f}"
            k_str = "-" if "clusters" not in lvl else f"{lvl['clusters']:,}"
            ar2 = "-" if lvl.get("adj_r2_raw") is None else f"{lvl['adj_r2_raw']:.4f}"
            print(f"{d:>5}  {row['pairs']:>13,d}  {rms:>8}  {rmsz:>9}  "
                  f"{red:>7}  {ml2:>8}  {med:>8}  {cosz:>9}  {k_str:>8}  {ar2:>8}")
        if len(target_info["dimensions"]) <= 4:
            for r in report["variance_explained_by_level"]:
                if r["per_dimension_adj_r2"]:
                    per_d = ", ".join(f"{k}={v:.4f}" for k, v in r["per_dimension_adj_r2"].items())
                    print(f"  Level {r['level']} 次元別 Adj_R2: {per_d}  (標準化全体 Adj_R2={r['adj_r2_z']:.4f})")
        s_rate = mono["per_track_strict_monotonic_rate"]
        l_rate = mono["per_track_leaf_closer_than_depth0_rate"]
        s_txt = (
            "-" if s_rate is None
            else f"{100.0 * s_rate:.2f}% (ランダム期待値 {100.0 * mono['random_baseline_strict_monotonic_rate']:.2f}%)"
        )
        l_txt = "-" if l_rate is None else f"{100.0 * l_rate:.2f}%"
        print(f"  単調性判定: RMS_L2単調減少={mono['rms_l2_strictly_decreasing']} / "
              f"CosSim(z)単調増加={mono['cosine_z_strictly_increasing']} / "
              f"Adj_R2単調増加={mono['adj_r2_strictly_increasing']}")
        print(f"  曲単位の順序整合: 全階層単調減少={s_txt} / 最深層 < 非共有={l_txt}")
        if report.get("code_sharing"):
            print("  コード共有: 標準化感情ベクトルのRMS距離（短縮率は非共有ペア比、pは全比較のHolm補正後）")
            for row in report["code_sharing"]:
                reduction = row["reduction_pct_z"]
                adjusted = row["p_value_holm"]
                reduction_text = "-" if reduction is None else f"{reduction:+.2f}%"
                adjusted_text = "-" if adjusted is None else f"{adjusted:.4f}"
                print(f"    {row['kind']} {row['level']}: pairs={row['shared_pairs']:,} "
                      f"reduction={reduction_text} p_holm={adjusted_text}")


def main():
    cli = parser()
    args = cli.parse_args()
    if args.semantic_ids and (args.summary or args.embedding or args.all):
        cli.error("--semantic-ids は --summary / --embedding / --all と同時に指定できません")
    if args.all and (args.summary or args.embedding):
        cli.error("--all は --summary / --embedding と同時に指定できません")
    if args.sample_pairs < 100:
        cli.error("--sample-pairs は100以上で指定してください")
    if args.permutations < 0:
        cli.error("--permutations は0以上で指定してください")
    if args.muse_matched and args.target != "valence-energy":
        cli.error("--muse-matched は --target valence-energy と同時に指定してください")
    try:
        catalogues = discover_catalogues(
            summary=args.summary,
            embedding=args.embedding,
            custom_files=args.semantic_ids,
            include_all=args.all,
        )
        matches = None
        if args.target == "muse":
            tracks, dims, matrix, target_info, matches = load_muse(args.muse)
            default_sub = "muse"
        elif args.target == "valence-energy":
            tracks, dims, matrix, target_info = load_valence_energy()
            default_sub = "valence_energy"
            if args.muse_matched:
                muse_tracks, _, _, muse_info, muse_matches = load_muse(args.muse)
                eligible = set(muse_tracks)
                keep = [index for index, track in enumerate(tracks) if track in eligible]
                tracks = [tracks[index] for index in keep]
                matrix = matrix[keep]
                by_track = {row["track_id"]: row for row in muse_matches}
                matches = [by_track[track] for track in tracks]
                target_info["muse_subset"] = muse_info
                default_sub = "valence_energy_muse_matched"
        else:
            tracks, dims, matrix, target_info = load_gems(
                path=args.gems,
                mode=args.mode,
                boundary_margin=args.boundary_margin,
            )
            default_sub = args.mode

        if args.target in ("muse", "valence-energy"):
            common = set(tracks)
            coverage = {}
            for label, id_file in catalogues:
                available = {row["track_id"] for row in records(id_file)}
                coverage[label] = len(set(tracks) & available)
                common &= available
            keep = [index for index, track in enumerate(tracks) if track in common]
            if len(keep) < 2:
                raise ValueError("感情ベクトルと全比較対象の Semantic ID に共通する曲が2曲未満です")
            tracks = [tracks[index] for index in keep]
            matrix = matrix[keep]
            if matches is not None:
                matches = [matches[index] for index in keep]
            target_info.update({"retained_rows": len(tracks), "catalogue_overlap": coverage,
                                "permutations": args.permutations, "seed": args.seed,
                                "distance": "RMS Euclidean; dimensions z-scored on common tracks",
                                "permutation_unit": f"track; jointly shuffle all {len(dims)} emotion dimensions",
                                "p_adjustment": "Holm across all prefix/level tests and catalogues"})

        results = {}
        for label, id_file in catalogues:
            results[label] = evaluate_catalogue(
                id_file=id_file,
                gems_tracks=tracks,
                gems_dims=dims,
                gems_matrix=matrix,
                requested_levels=args.levels,
                sample_pairs=args.sample_pairs,
                seed=args.seed,
                permutations=args.permutations if args.target in ("muse", "valence-energy") else None,
            )
        adjust_sharing_pvalues(results)
        output_dir = args.output or (OUTPUT / "emoeval" / default_sub)
        save_emoeval_outputs(output_dir, target_info, results)
        if matches is not None:
            save_muse_matches(output_dir, matches)
    except (FileNotFoundError, ValueError, OSError) as error:
        cli.error(str(error))

    print_report(target_info, results)
    print(f"\n保存先: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
