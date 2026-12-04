"""M3, O-information after unsupervised training (Appendix E of the proposal).
The M3 denoisers never saw two-member configurations, so pair densities, and hence
O-information, could not be read out. Here the same denoisers (same data, size, steps,
seeds) are retrained with two-member items added (p_pair=0.2), and the profile
readings are measured again with the density read-out at t_end=0.9.
O(X) = sum_i H(X_i) + H(X) - sum_pairs H(X_ij) for k=3; dimensions cancel, so the
read-out scale terms cancel as well.  usage: python m3_omega.py part nparts"""
import os, sys, json, math, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import gen
from train_ch4 import data_mix, STEPS
from exp_ch4 import entropies_true

part, nparts = int(sys.argv[1]), int(sys.argv[2])
OUTD = os.path.join(ROOT, "results", "ch4", "m3_omega"); os.makedirs(OUTD, exist_ok=True)
CK = os.path.join(ROOT, "ckpt"); logf = open(os.path.join(ROOT, "logs", f"m3_omega_p{part}.log"), "a")
PAIRS = [(0, 1), (0, 2), (1, 2)]
jobs = [(st, s) for st in ["none", "low", "medium", "high"] for s in range(3)]
for i, (st, s) in enumerate(jobs):
    if i % nparts != part: continue
    out = os.path.join(OUTD, f"{st}_s{s}.json")
    if os.path.exists(out): continue
    name = f"mix_{st}_s{s}_pair"; path = os.path.join(CK, name + ".pt")
    print("JOB", name, file=logf, flush=True)
    if os.path.exists(path):
        ck = torch.load(path, map_location=DEV); model = SetDenoiser(ck["d"], ck["h"]).to(DEV)
        model.load_state_dict(ck["state"]); model.eval()
    else:
        seed_all(s); X = data_mix(st)
        model, info = train_denoiser(X, "x", steps=STEPS, h=256, seed=s, p_pair=0.2, logf=logf)
        torch.save({"state": model.state_dict(), "d": X.shape[-1], "h": 256, "info": info}, path)
    mt, _, _ = gen.truth(st)
    seed_all(400 + s)
    Xte, _ = mt.sample(4000); Xh = Xte[:500]; te = 0.9
    lp3 = log_density(model, Xh, t_end=te)
    lp1 = sum(log_density(model, Xh[:, j:j + 1], t_end=te) for j in range(3))
    lp2 = sum(log_density(model, Xh[:, list(p)], t_end=te) for p in PAIRS)
    ms_ = mt.smoothed(te)
    tl3 = ms_.log_marg(Xh, [0, 1, 2]); tl1 = sum(ms_.log_marg(Xh[:, j:j + 1], [0]) for j in range(3))
    tl2 = sum(ms_.log_marg(Xh[:, list(p)], list(p)) for p in PAIRS)
    TC, Om = entropies_true(mt)
    row = {"setting": st, "seed": s, "TC_true": TC, "Omega_true": Om,
           "TC_learned": float((lp3 - lp1).mean()), "Omega_learned": float((-lp1 - lp3 + lp2).mean()),
           "TC_true_same_estimator": float((tl3 - tl1).mean()),
           "Omega_true_same_estimator": float((-tl1 - tl3 + tl2).mean())}
    save_json(row, out); print("DONE", json.dumps(row), file=logf, flush=True)
