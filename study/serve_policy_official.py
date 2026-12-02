"""Policy server for Physical Intelligence's official pi05_libero weights (see make_official_checkpoint.py)."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import traceback

import numpy as np

from serve_policy_steer import SteerablePi05

ROOT = Path(__file__).resolve().parent


def apply_adapter(policy, adapter_path):
    """Inject the LoRA adapter saved by finetune_expert.py and merge it into the weights."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    spec = json.loads((Path(adapter_path).parent / "adapter.json").read_text())
    inject_adapter_in_model(LoraConfig(r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=0.0,
                                       target_modules=spec["targets"]), policy.policy)
    weights = load_file(str(adapter_path))
    names = {n for n, _ in policy.policy.named_parameters() if "lora_" in n}
    assert names == set(weights), "adapter tensors do not match the injected LoRA layers"
    with torch.no_grad():
        for name, param in policy.policy.named_parameters():
            if name in weights:
                param.data = weights[name].to(device=param.device, dtype=torch.float32)
        merged = 0
        for module in policy.policy.modules():
            if isinstance(module, LoraLayer):
                module.merge()
                merged += 1
    policy.policy.eval()
    policy.metadata.update({"adapter": str(adapter_path), "adapter_layers_merged": merged})


def apply_expert_weights(policy, path):
    """Load full action-expert weights saved by finetune_expert.py --mode full-expert."""
    import torch
    from safetensors.torch import load_file
    weights = load_file(str(path))
    state = policy.policy.state_dict()
    assert set(weights) <= set(state), "expert weights do not match the policy"
    with torch.no_grad():
        for name, tensor in weights.items():
            state[name].copy_(tensor.to(device=state[name].device, dtype=state[name].dtype))
    policy.policy.eval()
    policy.metadata.update({"expert_weights": str(path), "expert_tensors_loaded": len(weights)})


def main(port, checkpoint, adapter=None):
    policy = SteerablePi05(checkpoint=checkpoint)
    if adapter and str(adapter).endswith("expert.safetensors"):
        apply_expert_weights(policy, adapter)
    elif adapter:
        apply_adapter(policy, adapter)
    print(json.dumps({"status": "ready", "port": port, "checkpoint": str(checkpoint), **policy.metadata}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = json.dumps({"status": "ready", "checkpoint": str(checkpoint), **policy.metadata}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError("Invalid payload size")
                data = np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False)
                noise = data["noise"] if "noise" in data.files else None
                result = policy.infer(data, data["prompt"].tolist(), seed=data["seed"].tolist(), noise=noise)
                buffer = io.BytesIO()
                np.savez(buffer, **result)
                payload = buffer.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
            except Exception as exc:
                traceback.print_exc()
                payload = json.dumps({"error": str(exc)}).encode()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints/pi05-libero-official"))
    p.add_argument("--adapter", default=None, help="adapter.safetensors from finetune_expert.py (merged at load)")
    a = p.parse_args()
    main(a.port, Path(a.checkpoint), a.adapter)
