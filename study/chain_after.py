"""Wait for a process to exit, then start the next supervisor (detached use)."""
import ctypes
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
pid = int(sys.argv[1])
handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
if handle:
    ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    ctypes.windll.kernel32.CloseHandle(handle)
with open(ROOT / "night-supervisor-v2.out", "a") as out:
    subprocess.run([str(ROOT / ".venv-sim/Scripts/python.exe"), "-u", "night_supervisor.py"] + sys.argv[2:],
                   cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
