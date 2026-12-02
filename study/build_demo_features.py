"""Extract frozen-policy context / action pairs from verified training demonstrations.

Run with the policy environment while serve_policy.py is running. The split is
by complete trajectory, stratified by instruction; no benchmark rollout is read.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import av
import numpy as np
import pyarrow.parquet as pq

from policy_client import PolicyClient

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/lerobot-libero"


class Demonstrations:
    def __init__(self, root=DATASET):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        self.episodes = []
        for p in sorted((self.root / "meta/episodes").rglob("*.parquet")):
            self.episodes.extend(pq.read_table(p).to_pylist())
        self.episodes.sort(key=lambda x: x["episode_index"])
        tasks = pq.read_table(self.root / "meta/tasks.parquet").to_pylist()
        self.prompts = {int(r["task_index"]): r["__index_level_0__"] for r in tasks}

    @lru_cache(maxsize=24)
    def data_file(self, chunk, file):
        p = self.root / self.info["data_path"].format(chunk_index=chunk, file_index=file)
        return pq.read_table(p).to_pandas()

    def data(self, meta):
        frame = self.data_file(meta["data/chunk_index"], meta["data/file_index"])
        rows = frame[frame.episode_index == meta["episode_index"]].sort_values("frame_index")
        assert len(rows) == meta["length"], (meta["episode_index"], len(rows), meta["length"])
        assert np.array_equal(rows.frame_index.to_numpy(), np.arange(len(rows)))
        assert rows.task_index.nunique() == 1
        return rows

    def frames(self, meta, key, indices):
        prefix = "videos/" + key
        p = self.root / self.info["video_path"].format(
            video_key=key, chunk_index=meta[prefix + "/chunk_index"], file_index=meta[prefix + "/file_index"])
        timestamps = float(meta[prefix + "/from_timestamp"]) + indices / self.fps
        result = []
        with av.open(str(p)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = 2
            container.seek(max(0, int(timestamps[0] / stream.time_base)), stream=stream, backward=True)
            i = 0
            for frame in container.decode(stream):
                t = float(frame.pts * stream.time_base)
                if t < timestamps[i] - 0.5 / self.fps:
                    continue
                assert abs(t - timestamps[i]) < 0.02, (p, t, timestamps[i])
                result.append(frame.to_ndarray(format="rgb24"))
                i += 1
                if i == len(indices):
                    break
        assert len(result) == len(indices), (p, len(result), len(indices))
        return np.stack(result)

    def episode_samples(self, meta, stride=20, horizon=10):
        rows = self.data(meta)
        # Exclude padded / synthetic end-of-trajectory labels.
        indices = np.arange(0, len(rows) - horizon + 1, stride)
        if not len(indices):
            raise ValueError("Episode too short for action horizon")
        action = np.stack(rows.action.to_list()).astype(np.float32)
        return {"image": self.frames(meta, "observation.images.image", indices),
                "wrist_image": self.frames(meta, "observation.images.image2", indices),
                "state": np.stack(rows["observation.state"].to_list())[indices].astype(np.float32),
                "expert_actions": np.stack([action[i:i+horizon] for i in indices]),
                "task_id": np.full(len(indices), rows.task_index.iloc[0], dtype=np.int32),
                "episode_id": np.full(len(indices), meta["episode_index"], dtype=np.int32),
                "frame_id": indices.astype(np.int32)}


def make_split(dataset, seed=20261018):
    by_task = {}
    for meta in dataset.episodes:
        task_id = int(dataset.data(meta).task_index.iloc[0])
        by_task.setdefault(task_id, []).append(meta["episode_index"])
    result = {}
    for task_id, episodes in sorted(by_task.items()):
        ordered = np.random.default_rng(seed + task_id).permutation(episodes).tolist()
        n_val = max(1, int(round(0.15 * len(ordered))))
        for i, eid in enumerate(ordered):
            result[str(eid)] = "validation" if i < n_val else "offline_test" if i < 2*n_val else "train"
    assert len(result) == len(dataset.episodes)
    return result


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dataset = Demonstrations()
    split = make_split(dataset)
    client = PolicyClient(args.port)
    protocol = {"dataset": json.loads((DATASET / "verified-manifest.json").read_text())["revision"],
                "model": {k: v for k, v in client.metadata.items() if k not in {"load_seconds", "status"}},
                "stride": args.stride, "horizon": 10, "batch_size": args.batch_size,
                "split_seed": 20261018, "splits": split, "prompts": dataset.prompts,
                "caveat": "Splits are held out from memory fitting, not from released base-model pretraining.",
                "image_transform": "dataset RGB videos already oriented correctly; no rotation",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = out / "protocol.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(protocol)), "Resume protocol changed"
    else:
        manifest.write_text(json.dumps(protocol, indent=2))
    total = 0
    start = time.perf_counter()
    pending = [m for m in dataset.episodes if not (out / f"episode-{m['episode_index']:04d}.npz").exists()]
    # Bounded prefetch overlaps AV1 decoding with GPU inference.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for i in range(min(4, len(pending))):
            futures[i] = pool.submit(dataset.episode_samples, pending[i], args.stride)
        for i, meta in enumerate(pending):
            samples = futures.pop(i).result()
            if i + 4 < len(pending):
                futures[i+4] = pool.submit(dataset.episode_samples, pending[i+4], args.stride)
            n = len(samples["state"])
            features, base, normalized_states = [], [], []
            for j in range(0, n, args.batch_size):
                sl = slice(j, min(j + args.batch_size, n))
                obs = {k: samples[k][sl] for k in ["image", "wrist_image", "state"]}
                prompts = [dataset.prompts[int(t)] for t in samples["task_id"][sl]]
                seeds = [int(e)*1000003 + int(f)*37 + 20261018
                         for e, f in zip(samples["episode_id"][sl], samples["frame_id"][sl])]
                result = client.infer(obs, prompts, seeds)
                features.append(result["features"].astype(np.float16))
                base.append(result["actions"][:, :10].astype(np.float32))
                normalized_states.append(result["normalized_state"].astype(np.float32))
            path = out / f"episode-{meta['episode_index']:04d}.npz"
            with path.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f, **{k: v for k, v in samples.items() if k not in {"image", "wrist_image"}},
                                    features=np.concatenate(features), base_actions=np.concatenate(base),
                                    normalized_state=np.concatenate(normalized_states))
            path.with_suffix(".partial").replace(path)
            total += n
            if i % 10 == 0 or i + 1 == len(pending):
                print(json.dumps({"completed_episodes": len(dataset.episodes)-len(pending)+i+1,
                                  "total_episodes": len(dataset.episodes), "new_samples": total,
                                  "seconds": time.perf_counter()-start}), flush=True)
    files = sorted(out.glob("episode-*.npz"))
    assert len(files) == len(dataset.episodes)
    entries = []
    for p in files:
        with np.load(p, allow_pickle=False) as data:
            assert all(np.isfinite(data[k]).all() for k in data.files)
            n = len(data["state"])
            entries.append({"file": p.name, "samples": n, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (out / "completion.json").write_text(json.dumps({"episodes": len(files), "samples": sum(x["samples"] for x in entries),
                                                    "files": entries}, indent=2))
    print("COMPLETE", len(files), "episodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="memory/demo-features")
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=8765)
    main(parser.parse_args())
