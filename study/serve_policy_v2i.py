"""Policy server for the round-4 searches: PI's official pi0.5 with the v2.i action expert (runs/ft-incremental-r1-r2),
the best model on the official test so far (721 / 2000)."""
import sys

from serve_policy_official import ROOT, main

if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8766
    main(port, ROOT / "checkpoints/pi05-libero-official", str(ROOT / "runs/ft-incremental-r1-r2/expert.safetensors"))
