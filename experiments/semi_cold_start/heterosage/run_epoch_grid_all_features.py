import subprocess
import sys
from pathlib import Path

script_path = Path(__file__).with_name("02_epoch_grid_search.py")

ingredient_options = ["maccs", "morgan", "rdkit"]
target_options = ["esm", "probert"]

skip_combinations = {}
#    ("morgan", "esm"),
#}

test_size = "0.05"
split_random_state = "66"
cv_random_state = "66"

for ingredient_feat in ingredient_options:
    for target_feat in target_options:
        if (ingredient_feat, target_feat) in skip_combinations:
            print(f"===== Skipping {ingredient_feat} + {target_feat} (already done) =====")
            continue

        print(f"===== Running {ingredient_feat} + {target_feat} =====")

        cmd = [
            sys.executable, str(script_path),
            "--ingredient_feats", ingredient_feat,
            "--target_feats", target_feat,
            "--test_size", test_size,
            "--split_random_state", split_random_state,
            "--cv_random_state", cv_random_state,
        ]

        subprocess.run(cmd, check=True)

print("All requested combinations completed.")