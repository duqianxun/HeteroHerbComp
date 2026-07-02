import os
import shutil
import subprocess
import sys
from pathlib import Path

# ingredient_feat_list = ["maccs", "morgan", "rdkit"]
# target_feat_list = ["esm", "probert"]

ingredient_feat_list = ["rdkit"]
target_feat_list = ["probert"]

# split seed
split_seeds = [11, 22, 33, 44, 55]

# train seed
train_seeds = [1, 2, 3]

test_size = "0.05"
script_path = Path(__file__).with_name("03_final_grouped_test.py")
repo_root = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").is_dir())

for ingredient_feat in ingredient_feat_list:
    for target_feat in target_feat_list:
        print("\n" + "=" * 60)
        print(f"Running combination: {ingredient_feat} + {target_feat}")
        print("=" * 60)

        output_dir = repo_root / "results" / "semi_cold_start" / "heterosage" / f"{ingredient_feat}_{target_feat}"
        output_dir_new = output_dir / "repeated_tests"

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir_new, exist_ok=True)

        run_id = 1

        for split_seed in split_seeds:
            for train_seed in train_seeds:
                print(
                    f"\n===== Run {run_id} | "
                    f"split_seed={split_seed}, train_seed={train_seed} ====="
                )

                cmd = [
                    sys.executable,
                    str(script_path),
                    "--ingredient_feats",
                    ingredient_feat,
                    "--target_feats",
                    target_feat,
                    "--test_size",
                    test_size,
                    "--random_state",
                    str(split_seed),
                    "--train_seed",
                    str(train_seed),
                ]

                #  run 
                if run_id == 1:
                    cmd.append("--save_plot")

                subprocess.run(cmd, check=True)

                src_result = os.path.join(output_dir, "test_results.json")
                dst_result = os.path.join(
                    output_dir_new,
                    f"test_results_split{split_seed}_train{train_seed}.json",
                )

                if os.path.exists(src_result):
                    shutil.move(src_result, dst_result)
                    print(f"Saved: {dst_result}")
                else:
                    print(f"Warning: {src_result} not found!")

                src_pred = os.path.join(output_dir, "pred_all_pairs.csv")
                dst_pred = os.path.join(
                    output_dir_new,
                    f"pred_split{split_seed}_train{train_seed}.csv",
                )

                if os.path.exists(src_pred):
                    shutil.copy2(src_pred, dst_pred)
                    print(f"Copied: {dst_pred}")
                else:
                    print(f"Warning: {src_pred} not found!")

                if run_id == 1:
                    image_files = ["training_loss_curve.png", "final_regression.png"]

                    for fname in image_files:
                        src_img = os.path.join(output_dir, fname)
                        dst_img = os.path.join(
                            output_dir_new,
                            fname.replace(".png", "_example.png"),
                        )

                        if os.path.exists(src_img):
                            shutil.move(src_img, dst_img)
                            print(f"Moved: {dst_img}")
                        else:
                            print(f"Warning: {src_img} not found!")

                run_id += 1

        print(f"\nFinished combination: {ingredient_feat} + {target_feat}")

print("\nAll combinations completed.")
