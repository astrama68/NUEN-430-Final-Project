"""
run_all.py
Regenerate the frozen geometry map, all verification plots, all study figures,
and all numerical summary tables in one command.

Usage:
    python run_all.py
"""

import subprocess
import sys

COMMANDS = [
    [sys.executable, "geometry.py"],
    [sys.executable, "run_verification.py"],
    [sys.executable, "run_logo_study.py"],
    [sys.executable, "run_iteration_study.py"],
    [sys.executable, "run_criticality_search.py"],
]


def main() -> None:
    for cmd in COMMANDS:
        print("\n" + "=" * 72)
        print("Running:", " ".join(cmd))
        print("=" * 72)
        subprocess.run(cmd, check=True)
    print("\nAll data, figures, and tables regenerated successfully.")


if __name__ == "__main__":
    main()