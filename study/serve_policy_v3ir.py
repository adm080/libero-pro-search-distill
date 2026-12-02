"""Policy server: PI's official pi0.5 with the v3.ir action expert (EMA weights, copied to runs/m7 by
train_eval_queue.py)."""
import sys

from serve_policy_official import ROOT, main

if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8766
    main(port, ROOT / "checkpoints/pi05-libero-official", str(ROOT / "runs/m7/expert.safetensors"))
