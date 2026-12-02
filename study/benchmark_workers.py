"""Independent simulation processes; official reset and step code is unchanged."""
import contextlib
import io
import multiprocessing as mp
import traceback


def worker(connection, kind):
    from benchmark_runtime import activate_benchmark, policy_observation
    activate_benchmark(kind)
    from libero.libero import benchmark
    from run_batched_benchmark import Slot
    slot, suites = Slot(), {}
    try:
        while True:
            command, value = connection.recv()
            if command == "prepare":
                job, seed = value
                if job["suite"] not in suites:
                    with contextlib.redirect_stdout(io.StringIO()):
                        suites[job["suite"]] = benchmark.get_benchmark_dict()[job["suite"]]()
                slot.prepare(suites[job["suite"]], job, seed)
                connection.send(("ok", {"observation": policy_observation(slot.obs),
                                         "task": slot.task.name, "instruction": slot.task.language,
                                         "initial_state": slot.initial,
                                         "initial_observation_sha256": slot.initial_observation_sha}))
            elif command == "step":
                slot.step(value)
                connection.send(("ok", {"observation": policy_observation(slot.obs),
                                         "success": bool(slot.done), "reward": slot.rewards[-1]}))
            elif command == "close":
                slot.close()
                connection.send(("ok", None))
                break
            else:
                raise ValueError(command)
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        slot.close()
        connection.close()


class SimulationPool:
    def __init__(self, count, benchmark):
        self.connections, self.processes = [], []
        ctx = mp.get_context("spawn")
        for _ in range(count):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, benchmark), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def call(self, command, values):
        for i, value in values.items():
            self.connections[i].send((command, value))
        results = {}
        for i in values:
            if not self.connections[i].poll(180):
                raise TimeoutError(f"Simulator worker {i} timed out during {command}")
            status, result = self.connections[i].recv()
            if status != "ok":
                raise RuntimeError(f"Simulator worker {i}: {result}")
            results[i] = result
        return results

    def close(self):
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.send(("close", None))
                except (OSError, EOFError):
                    pass
        for connection, process in zip(self.connections, self.processes):
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            connection.close()
