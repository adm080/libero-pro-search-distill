"""Local-only policy process, separate from the benchmark's legacy Python stack."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import traceback
import numpy as np

from pi05_policy import FrozenPi05, ROOT


def main(port):
    policy = FrozenPi05()
    evidence = ROOT / "evidence/policy"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "server-model.json").write_text(json.dumps(policy.metadata, indent=2))
    print(json.dumps({"status": "ready", "port": port, **policy.metadata}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = json.dumps({"status": "ready", **policy.metadata}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("Invalid payload size")
                data = np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False)
                prompt = data["prompt"].tolist()
                result = policy.infer(data, prompt, seed=data["seed"].tolist())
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
    parser.add_argument("--port", type=int, default=8765)
    main(parser.parse_args().port)
