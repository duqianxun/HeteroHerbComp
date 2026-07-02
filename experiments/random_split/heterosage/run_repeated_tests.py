import os
import subprocess
import shutil
import sys
from pathlib import Path

ingredient_feat = "maccs"
target_feat = "probert"
repo_root = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").is_dir())
output_dir = repo_root / "results" / "random_split" / "heterosage" / f"{ingredient_feat}_{target_feat}"
os.makedirs(output_dir, exist_ok=True)
script_path = Path(__file__).with_name("04_final_test.py")

for i in range(1, 11):
    print(f"===== Running {i}/10 =====")
    
    subprocess.run([
        sys.executable, str(script_path),
        "--ingredient_feats", ingredient_feat,
        "--target_feats", target_feat
    ], check=True)
    
    src_file = os.path.join(output_dir, "test_results.json")
    
    dst_file = os.path.join(output_dir, f"test_results{i:02d}.json")
    
    if os.path.exists(src_file):
        shutil.move(src_file, dst_file)
        print(f"Saved: {dst_file}")
    else:
        print(f"Warning: {src_file} not found!")
