"""check_spills.py LIB BUDGET: fail when a kernel's per-thread stack (spills and calls) outgrows its budget.

cuobjdump --dump-resource-usage gives each function's STACK per architecture. BUDGET lines are `function arch bytes`,
`*` matching any architecture; a function without a line may use 8 bytes (the call ABI's frame), and every budget gets
10% headroom for toolchain drift. Function and arch may be fnmatch patterns. Prints the table either way.
"""
import fnmatch
import os
import re
import shutil
import subprocess
import sys


def usage(lib):
    tool = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
    out = subprocess.run([tool, "--dump-resource-usage", lib], capture_output=True, text=True, check=True).stdout
    arch, rows = None, []
    for line in out.splitlines():
        if m := re.search(r"arch = (sm_\d+a?)", line):
            arch = m.group(1)
        elif m := re.search(r"Function ([^:\s]+):", line):
            fn = m.group(1)
        elif m := re.search(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", line):
            rows.append((arch, fn, int(m.group(1)), int(m.group(2)) + int(m.group(3))))
    return rows


def main(lib, budget_file):
    budget = {}
    for line in open(budget_file):
        if line.strip() and not line.startswith("#"):
            fn, arch, nbytes = line.split()
            budget[(fn, arch)] = int(nbytes)
    rows = usage(lib)
    if not rows:
        sys.exit(f"!! no resource usage parsed from {lib}: cuobjdump's format changed?")
    bad = 0
    for arch, fn, reg, stack in rows:
        allowed = budget.get((fn, arch), budget.get((fn, "*")))
        if allowed is None:
            allowed = next((b for (f, a), b in budget.items() if fnmatch.fnmatch(fn, f) and fnmatch.fnmatch(arch, a)), 8)
        over = stack > allowed * 1.1
        bad += over
        print(f"{'OVER' if over else 'ok  '} {arch:7s} {fn[:60]:60s} REG {reg:3d} STACK {stack:5d} (budget {allowed})")
    if bad:
        sys.exit(f"!! {bad} kernel(s) spill past their budget: fix the spills or raise the budget in {budget_file}")


if __name__ == "__main__":
    main(*sys.argv[1:])
