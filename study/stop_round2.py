"""Stop round 2 and its random-search control on both PCs (run from robot-benchmarks with any Python).

Stops, here: the round-2 night supervisor and its stage, the round-2 suite queue, the PC2 chain and
coordinator, and the PC2 runner; on PC2: their supervisors, simulators and policy servers. Everything
written so far stays on disk and is resumable.
"""
import subprocess
import sys

sys.path.insert(0, ".")
import pc2_coordinator as pc2  # noqa: E402

PATTERNS = ["round2-plan", "ft-pro-position-r2", "run_after.py", "long_dycors_pc2.py", "long-random-plan",
            "pc2_window.py", "long-dycors-r2-plan", "balance_eval.py", "eval-goal-here"]
cmd = ("$all = Get-CimInstance Win32_Process; $ids = New-Object System.Collections.Generic.HashSet[int]; "
       "foreach ($p in $all) { foreach ($pat in @('" + "','".join(PATTERNS) + "')) { if ([string]$p.CommandLine -like \"*$pat*\") { [void]$ids.Add([int]$p.ProcessId) } } }; "
       "do { $n = $ids.Count; foreach ($p in $all) { if ($ids.Contains([int]$p.ParentProcessId)) { [void]$ids.Add([int]$p.ProcessId) } } } while ($ids.Count -gt $n); "
       "foreach ($i in $ids) { Stop-Process -Id $i -Force -ErrorAction SilentlyContinue }; \"stopped $($ids.Count) local processes\"")
print(subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip())
for pattern in ["night_supervisor.py", "long_dycors.py", "scene_dycors.py", "serve_policy"]:
    print("PC2", pattern, pc2.kill_tree(pattern))
