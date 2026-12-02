"""Print a per-scene DYCORS report (the supervisor calls this after the stage completes)."""
import sys
from pathlib import Path

if __name__ == "__main__":
    print((Path(sys.argv[1]) / "report.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())
