import os
import shutil
import subprocess
import sys
from pathlib import Path

ingredient_feat_list = ["maccs", "morgan", "rdkit"]
target_feat_list = ["esm", "probert"]

test_size = "0.05"
random_state = "66"
num_runs = 20

script_path = Path(__file__).with_name("03_final_grouped_test.py")
repo_root = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").is_dir())

for ingredient_feat in ingredient_feat_list:
    for target_feat in target_feat_list:
        print("\n" + "=" * 60)
        print(f"Running combination: {ingredient_feat} + {target_feat}")
        print("=" * 60)

        output_dir = repo_root / "results" / "semi_cold_start" / "hgt" / f"{ingredient_feat}_{target_feat}"
        output_dir_new = output_dir / "repeated_tests"

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir_new, exist_ok=True)

        for i in range(1, num_runs + 1):
            print(f"\n===== Running {i}/{num_runs} =====")

            cmd = [
                sys.executable, str(script_path),
                "--ingredient_feats", ingredient_feat,
                "--target_feats", target_feat,
                "--test_size", test_size,
                "--random_state", random_state
            ]

            if i == 1:
                cmd.append("--save_plot")

            subprocess.run(cmd, check=True)

            src_result = os.path.join(output_dir, "test_results.json")
            dst_result = os.path.join(output_dir_new, f"test_results{i:02d}.json")

            if os.path.exists(src_result):
                shutil.move(src_result, dst_result)
                print(f"Saved: {dst_result}")
            else:
                print(f"Warning: {src_result} not found!")

            src_pred = os.path.join(output_dir, "pred_all_pairs.csv")
            dst_pred = os.path.join(output_dir_new, f"pred_all_pairs{i:02d}.csv")

            if os.path.exists(src_pred):
                shutil.copy2(src_pred, dst_pred)
                print(f"Copied: {dst_pred}")
            else:
                print(f"Warning: {src_pred} not found!")

            if i == 1:
                image_files = ["training_loss_curve.png", "final_regression.png"]

                for fname in image_files:
                    src_img = os.path.join(output_dir, fname)
                    dst_img = os.path.join(output_dir_new, fname.replace(".png", "1.png"))

                    if os.path.exists(src_img):
                        shutil.move(src_img, dst_img)
                        print(f"Moved: {dst_img}")
                    else:
                        print(f"Warning: {src_img} not found!")

        print(f"\nFinished combination: {ingredient_feat} + {target_feat}")

print("\nAll combinations completed.")
