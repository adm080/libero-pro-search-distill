"""Wait for a process to exit, then run a command here (detached use): run_after.py <pid> <log> <command...>"""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
pid, logfile, command = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
if handle:
    ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    ctypes.windll.kernel32.CloseHandle(handle)
with open(ROOT / logfile, "a") as out:
    out.write(time.strftime("%Y-%m-%d %H:%M:%S") + f" pid {pid} exited; running {' '.join(command)}\n")
    out.flush()
    subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
