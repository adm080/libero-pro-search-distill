"""Version-neutral, NumPy-only local policy protocol."""
import io
import json
import urllib.request
import numpy as np


class PolicyClient:
    def __init__(self, port=8765):
        self.url = f"http://127.0.0.1:{port}"
        self.metadata = json.load(urllib.request.urlopen(self.url, timeout=10))

    def infer(self, obs, prompt, seed=7):
        buffer = io.BytesIO()
        np.savez(buffer, **obs, prompt=np.asarray(prompt), seed=np.asarray(seed))
        request = urllib.request.Request(self.url + "/infer", data=buffer.getvalue(),
                                         headers={"Content-Type": "application/octet-stream"})
        response = urllib.request.urlopen(request, timeout=120)
        with np.load(io.BytesIO(response.read()), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
