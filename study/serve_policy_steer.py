"""Local policy process for the steering study.

Same frozen Pi0.5 weights and preprocessing as serve_policy.py. The only addition:
a request may carry its own flow-matching start noise (batch x 50 x 32), so a
search procedure can choose the policy's sampling noise. Without it, noise comes
from the per-example seeds exactly as before.
"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import time
import traceback

import numpy as np
import torch

from pi05_policy import FrozenPi05, ROOT, batch_from_observation


class SteerablePi05(FrozenPi05):
    @torch.inference_mode()
    def infer(self, obs, prompt, seed=7, noise=None):
        self._vision.clear()
        batch = self.preprocess(batch_from_observation(obs, prompt))
        batch_size = len(batch["observation.state"])
        if noise is None:
            seeds = [int(seed) + i for i in range(batch_size)] if np.ndim(seed) == 0 else list(seed)
            noise = torch.stack([torch.randn((50, 32), device="cuda",
                                  generator=torch.Generator(device="cuda").manual_seed(int(s))) for s in seeds])
        else:
            noise = torch.as_tensor(np.asarray(noise, dtype=np.float32), device="cuda")
            assert noise.shape == (batch_size, 50, 32), noise.shape
        torch.cuda.synchronize()
        start = time.perf_counter()
        normalized = self.policy.predict_action_chunk(batch, noise=noise)
        actions = self.postprocess(normalized).cpu().numpy()
        vision = torch.cat(self._vision).reshape(3, batch_size, -1)[:2]
        features = vision.permute(1, 0, 2).reshape(batch_size, -1).cpu().numpy()
        torch.cuda.synchronize()
        assert actions.shape == (batch_size, 50, 7) and np.isfinite(actions).all()
        return {"actions": actions, "features": features,
                "inference_seconds": np.asarray(time.perf_counter() - start)}


def main(port):
    policy = SteerablePi05()
    print(json.dumps({"status": "ready", "port": port, **policy.metadata}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = json.dumps({"status": "ready", "steerable_noise": True, **policy.metadata}).encode()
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    main(parser.parse_args().port)
