import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run repeated one-hot GNN baseline final tests.")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="baseline_onehot_random_split")
    args = parser.parse_args()

    script_path = Path(__file__).with_name("03_final_test.py")
    output_dir = Path(args.output_dir)

    for run_idx in range(1, args.repeats + 1):
        print(f"Running baseline final test {run_idx}/{args.repeats}")
        subprocess.run(
            [sys.executable, str(script_path), "--output_dir", args.output_dir],
            check=True,
        )

        source = output_dir / "test_results.json"
        destination = output_dir / f"test_results{run_idx:02d}.json"
        if not source.exists():
            raise FileNotFoundError(f"Expected result file not found: {source}")
        if destination.exists():
            destination.unlink()
        shutil.move(str(source), str(destination))
        print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
