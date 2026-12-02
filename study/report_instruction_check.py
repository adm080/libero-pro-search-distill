"""Re-render an instruction-check report from its saved episodes (the supervisor calls this)."""
import argparse
from pathlib import Path

from instruction_check import load_base, write_report

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--reference", default="runs/pro-task-noise")
    a = p.parse_args()
    lines = write_report(Path(a.run), load_base(a.reference))
    print("\n".join(lines).encode("ascii", "replace").decode())
