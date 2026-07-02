import os
import subprocess
import itertools
import sys
from pathlib import Path


TARGET_SCRIPT = Path(__file__).with_name("zero_feature_ablation_final_test.py")
REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").is_dir())
INGREDIENT_FEATS = "rdkit"
TARGET_FEATS = "esm"
RUNS_PER_COMBO = 10
RANDOM_STATE = 66


def ablation_output_path(output_suffix: str) -> Path:
    return REPO_ROOT / "results" / "ablation" / "heterosage" / f"{INGREDIENT_FEATS}_{TARGET_FEATS}" / output_suffix


def main():
    features = ['herb', 'ingredient', 'target']
    
    combinations = []
    for r in range(1, len(features) + 1):
        combinations.extend(list(itertools.combinations(features, r)))

    for combo in combinations:
        combo_list = sorted(list(combo))
        
        zero_args = ["--zero_features"] + combo_list
        combo_name = " + ".join(combo_list)
        output_suffix = 'zero_' + '_'.join(combo_list)
        output_dir = ablation_output_path(output_suffix)

        print(f"\n==================================================")
        print(f"Setting: {combo_name}")
        print(f"Output directory: {output_dir}")
        print(f"==================================================")

        for i in range(1, RUNS_PER_COMBO + 1):
            cmd = [
                sys.executable, str(TARGET_SCRIPT),
                "--ingredient_feats", INGREDIENT_FEATS,
                "--target_feats", TARGET_FEATS,
                "--random_state", str(RANDOM_STATE)
            ] + zero_args

            if i == 1:
                cmd.append("--save_plot")

            print(f"\n---> [{combo_name}] run {i}/{RUNS_PER_COMBO} (seed: {RANDOM_STATE})")
            
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Failed with return code: {e.returncode}")
                continue

            original_json_path = output_dir / 'test_results.json'
            new_json_path = output_dir / f'test_results{i:02d}.json'

            if os.path.exists(original_json_path):
                if os.path.exists(new_json_path):
                    os.remove(new_json_path)
                
                os.rename(original_json_path, new_json_path)
                print(f"Saved: {new_json_path}")
            else:
                print(f"Missing expected result file: {original_json_path}")

    print("\nCompleted all HeteroSAGE zero-feature ablation runs.")

if __name__ == '__main__':
    main()
