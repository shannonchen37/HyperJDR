"""Three follow-up checks of the synthetic program (2026-12-04).
W  width:   JiT vs DDPM with network width h set against the feature dimension
            (d=512,h=1024: wider than d; d=64,h=32: narrower than d). N=2000.
S  small N: JiT vs DDPM at d=64, N in {500, 10000}, 256 conditional samples per
            member, so the Monte Carlo floor of the sampled error (~0.41/256) is ~0.002.
R  reach:   A3 with R=64 rounds and observation spring sigma in {0.5, 1, 2}.
usage: python checks_extra.py part nparts"""
import os, sys, json, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import exp_ch3 as e3
import gen
part, nparts = int(sys.argv[1]), int(sys.argv[2])
OD = os.path.join(ROOT, "results", "extra"); os.makedirs(OD, exist_ok=True)
logf = open(os.path.join(ROOT, "logs", f"extra_p{part}.log"), "a")

def run_jd(d, N, seed, h, nsamp):
    seed_all(2000 + seed)
    U = e3.embed_mat(d)
    ctr, ptr = e3.gen_curve(N); cte, pte = e3.gen_curve(2000)
    Xtr = ctr @ U.T; Xte = cte @ U.T
    var = ((Xte[:, 0] - Xte[:, 0].mean(0)) ** 2).sum(-1).mean()
    mu = e3.truth_curve(pte) @ U.T
    out = {"d": d, "N": N, "seed": seed, "h": h, "nsamp": nsamp}
    for pred, name in [("x", "jit"), ("eps", "ddpm")]:
        model, info = train_denoiser(Xtr, pred, steps=e3.STEPS, h=h, seed=seed, logf=logf)
        xh = cond_mean_query(model, Xte, 0, t_q=1e-3)
        out[f"{name}_query"] = float(((xh - mu) ** 2).sum(-1).mean() / var)
        acc = torch.zeros_like(mu)
        for c in range(nsamp // 16):
            acc += cond_samples(model, Xte, 0, n=16, steps=50).sum(0)
        out[f"{name}_odemean"] = float(((acc / (nsamp // 16 * 16) - mu) ** 2).sum(-1).mean() / var)
        out[f"{name}_train_s"] = info["train_time_s"]
        del model; torch.cuda.empty_cache()
    return out

def run_reach(sig, R=64):
    import exp_ch4 as e4
    from train_ch4 import load
    res = []
    for s in range(3):
        model = load(f"mix_medium_s{s}")
        G = gen.make_hypergraph("medium", seed=200 + s)
        rs = np.random.RandomState(s)
        for src in rs.choice(G["n"], 10, replace=False):
            hd = e4.hop_dist(G["n"], G["E"], int(src))
            Xp = G["Xo"].clone(); Xp[src, 0] += 2.0
            ra, rb = [], []
            e4.rounds(model, G["Xo"], G["Wo"], sig, G["E"], t=0.7, R=R, eta=0.02, S=4, seed=123, record=lambda r, X: ra.append(X.clone()))
            e4.rounds(model, Xp, G["Wo"], sig, G["E"], t=0.7, R=R, eta=0.02, S=4, seed=123, record=lambda r, X: rb.append(X.clone()))
            for r in [8, 16, 32, 64]:
                dl = (rb[r - 1] - ra[r - 1]).norm(dim=-1)
                for hh in range(5):
                    sel = hd == hh
                    if sel.any(): res.append({"seed": s, "round": r, "hop": hh, "resp": float(dl[sel].mean())})
        del model
    agg = {}
    for row in res: agg.setdefault((row["round"], row["hop"]), []).append(row["resp"])
    return {"sigma": sig, "table": [{"round": r, "hop": h, "mean_resp": float(np.mean(v))} for (r, h), v in sorted(agg.items())]}

jobs = []
for s in range(3):
    jobs.append((f"W_d512_h1024_s{s}", run_jd, (512, 2000, s, 1024, 16)))
    jobs.append((f"W_d64_h32_s{s}", run_jd, (64, 2000, s, 32, 16)))
    for N in (500, 10000):
        jobs.append((f"S_d64_N{N}_s{s}", run_jd, (64, N, s, 256, 256)))
for sig in (0.5, 1.0, 2.0):
    jobs.append((f"R_sigma{sig}", run_reach, (sig,)))
for i, (name, fn, args) in enumerate(jobs):
    if i % nparts != part: continue
    path = os.path.join(OD, name + ".json")
    if os.path.exists(path): continue
    print("JOB", name, file=logf, flush=True)
    res = fn(*args); save_json(res, path)
    print("DONE", name, json.dumps(res)[:300], file=logf, flush=True)
