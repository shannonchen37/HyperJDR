# N sweep of Section 3.4 at d=64 (both targets work there). Same run_34 as exp_ch3.py.
import sys, os, json
from exp_ch3 import run_34, ROOT
from common import save_json
part, nparts = int(sys.argv[1]), int(sys.argv[2])
jobs = [(64, N, s) for N in (500, 10000) for s in (0, 1, 2)]
od = os.path.join(ROOT, "results", "ch3", "34"); os.makedirs(od, exist_ok=True)
logf = open(os.path.join(ROOT, "logs", f"ch3_34_d64_p{part}.log"), "a")
for i, (d, N, s) in enumerate(jobs):
    if i % nparts != part: continue
    path = os.path.join(od, f"d{d}_N{N}_s{s}.json")
    if os.path.exists(path): continue
    print("JOB", d, N, s, file=logf, flush=True)
    res = run_34(d, N, s, logf)
    save_json(res, path)
    print("DONE", d, N, s, file=logf, flush=True)
