"""Re-render an official-protocol report (the supervisor calls this)."""
import sys
from pathlib import Path

from official_protocol import report

if __name__ == "__main__":
    out = Path(sys.argv[1])
    task = "task" in out.name
    published = ({"libero_spatial": .01, "libero_object": .01, "libero_goal": .00, "libero_10": .01} if task else
                 {"libero_spatial": .20, "libero_object": .17, "libero_goal": .38, "libero_10": .08})
    print("\n".join(report(out, published)))
