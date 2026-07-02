import argparse
import json
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


FIXED_INGREDIENT_FEATS = "maccs"
FIXED_TARGET_FEATS = "esm"

FIXED_RANDOM_STATE = 66

DEFAULT_REPEATS = 10


def build_all_settings():
    """
    Build the seven non-empty zero-feature ablation settings.
    """
    feature_types = ["herb", "ingredient", "target"]
    settings = []

    for r in [1, 2, 3]:
        settings.extend(list(combinations(feature_types, r)))

    return settings


def combo_to_name(combo):
    if len(combo) == 0:
        return "baseline"
    return "zero_" + "_".join(combo)


def combo_to_str(combo):
    if len(combo) == 0:
        return "none"
    return " ".join(combo)


def ablation_output_path(ingredient_feats, target_feats, combo_name):
    return repo_root() / "results" / "ablation" / "hgt" / f"{ingredient_feats}_{target_feats}" / combo_name


def build_command(script_path, ingredient_feats, target_feats, random_state, combo):
    cmd = [
        sys.executable,
        str(script_path),
        "--ingredient_feats", ingredient_feats,
        "--target_feats", target_feats,
        "--random_state", str(random_state),
    ]

    if len(combo) > 0:
        cmd.extend(["--zero_features", *combo])

    return cmd


def safe_read_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Run HGT zero-feature ablation settings."
    )
    parser.add_argument(
        "--script_path",
        type=str,
        default=str(Path(__file__).with_name("zero_feature_ablation_final_test.py")),
        help="Path to the single-run HGT zero-feature ablation script."
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of repeated runs per setting."
    )
    parser.add_argument(
        "--ingredient_feats",
        type=str,
        default=FIXED_INGREDIENT_FEATS,
        choices=["maccs", "morgan", "rdkit"],
        help="Ingredient feature type."
    )
    parser.add_argument(
        "--target_feats",
        type=str,
        default=FIXED_TARGET_FEATS,
        choices=["esm", "probert"],
        help="Target feature type."
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=FIXED_RANDOM_STATE,
        help="Random seed used for the grouped pair split and model initialization."
    )
    args = parser.parse_args()

    script_path = Path(args.script_path).resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Ablation script not found: {script_path}")

    ingredient_feats = args.ingredient_feats
    target_feats = args.target_feats
    random_state = args.random_state
    repeats = args.repeats

    all_settings = build_all_settings()

    root_output_dir = (
        repo_root()
        / "results"
        / "ablation"
        / "hgt"
        / f"{ingredient_feats}_{target_feats}"
        / f"summary_{repeats}runs_fixed{random_state}"
    )
    logs_dir = root_output_dir / "logs"
    raw_results_dir = root_output_dir / "raw_results"

    root_output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_results_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    print("=" * 90)
    print(f"Script: {script_path}")
    print(f" Ingredient Feature: {ingredient_feats}")
    print(f" Target Feature    : {target_feats}")
    print(f" Random State      : {random_state}")
    print(f" Ablation Settings : {len(all_settings)}")
    print(f" Repeats per Setting: {repeats}")
    print("=" * 90)

    for setting_idx, combo in enumerate(all_settings, start=1):
        combo_name = combo_to_name(combo)
        combo_str = combo_to_str(combo)

        print(f"\n[{setting_idx}/{len(all_settings)}] Setting: {combo_name}")

        for run_idx in range(1, repeats + 1):
            print(f"  -> Run {run_idx}/{repeats}")

            cmd = build_command(
                script_path=script_path,
                ingredient_feats=ingredient_feats,
                target_feats=target_feats,
                random_state=random_state,
                combo=combo
            )

            completed = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8"
            )

            stdout_log = logs_dir / f"{combo_name}_run{run_idx}_stdout.log"
            stderr_log = logs_dir / f"{combo_name}_run{run_idx}_stderr.log"

            stdout_log.write_text(completed.stdout, encoding="utf-8")
            stderr_log.write_text(completed.stderr, encoding="utf-8")

            if completed.returncode != 0:
                print(f"     Failed with return code: {completed.returncode}")
                all_records.append({
                    "setting_name": combo_name,
                    "zero_features": combo_str,
                    "run_idx": run_idx,
                    "ingredient_feats": ingredient_feats,
                    "target_feats": target_feats,
                    "random_state": random_state,
                    "status": "failed",
                    "return_code": completed.returncode,
                    "stdout_log": str(stdout_log),
                    "stderr_log": str(stderr_log),
                })
                continue

            result_json_path = ablation_output_path(
                ingredient_feats, target_feats, combo_name
            ) / "test_results.json"

            if not result_json_path.exists():
                print(f"     Missing result file: {result_json_path}")
                all_records.append({
                    "setting_name": combo_name,
                    "zero_features": combo_str,
                    "run_idx": run_idx,
                    "ingredient_feats": ingredient_feats,
                    "target_feats": target_feats,
                    "random_state": random_state,
                    "status": "missing_result_json",
                    "return_code": completed.returncode,
                    "stdout_log": str(stdout_log),
                    "stderr_log": str(stderr_log),
                })
                continue

            copied_json_path = raw_results_dir / f"{combo_name}_run{run_idx}_test_results.json"
            shutil.copy2(result_json_path, copied_json_path)

            result_data = safe_read_json(result_json_path)
            record = {
                "setting_name": combo_name,
                "zero_features": combo_str,
                "run_idx": run_idx,
                "ingredient_feats": ingredient_feats,
                "target_feats": target_feats,
                "random_state": random_state,
                "status": "success",
                "return_code": completed.returncode,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "result_json": str(copied_json_path),
            }
            record.update(result_data)
            all_records.append(record)

            print(
                f"     : Test_R2={result_data.get('Test_R2', 'NA')}, "
                f"Test_RMSE={result_data.get('Test_RMSE', 'NA')}"
            )

    results_df = pd.DataFrame(all_records)

    results_csv_path = root_output_dir / "ablation_8settings_results.csv"
    results_xlsx_path = root_output_dir / "ablation_8settings_results.xlsx"
    results_json_path = root_output_dir / "ablation_8settings_results.json"
    stats_csv_path = root_output_dir / "ablation_8settings_stats.csv"
    stats_xlsx_path = root_output_dir / "ablation_8settings_stats.xlsx"

    results_df.to_csv(results_csv_path, index=False, encoding="utf-8-sig")
    results_df.to_excel(results_xlsx_path, index=False)

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    success_df = results_df[results_df["status"] == "success"].copy()

    metric_cols = [
        "Train_MSE", "Train_RMSE", "Train_MAE", "Train_R2",
        "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2"
    ]
    metric_cols = [c for c in metric_cols if c in success_df.columns]

    if len(success_df) > 0 and metric_cols:
        stats_df = success_df.groupby(
            ["setting_name", "zero_features"], as_index=False
        )[metric_cols].agg(["mean", "std"])

        stats_df.columns = [
            "_".join(col).strip("_") if isinstance(col, tuple) else col
            for col in stats_df.columns.values
        ]
        stats_df.to_csv(stats_csv_path, index=False, encoding="utf-8-sig")
        stats_df.to_excel(stats_xlsx_path, index=False)
    else:
        stats_df = pd.DataFrame()
        stats_df.to_csv(stats_csv_path, index=False, encoding="utf-8-sig")
        stats_df.to_excel(stats_xlsx_path, index=False)

    print("\n" + "=" * 90)
    print(f"Results CSV: {results_csv_path}")
    print(f"Results XLSX: {results_xlsx_path}")
    print(f"Results JSON: {results_json_path}")
    print(f"Stats CSV: {stats_csv_path}")
    print(f"Stats XLSX: {stats_xlsx_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
