"""Policy server for round 3: PI's official pi0.5 with the round-2 action expert (runs/ft-pro-position-r2)."""
import sys

from serve_policy_official import ROOT, main

if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8766
    main(port, ROOT / "checkpoints/pi05-libero-official", str(ROOT / "runs/ft-pro-position-r2/expert.safetensors"))
