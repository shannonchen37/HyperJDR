"""Train the denoisers used by the Appendix E experiments (JiT, clean prediction).

mix_<setting>_s<seed>: generated role/group-type hyperedges, k=3, d=16
ring_<rho>_s<seed>   : exchangeable Gaussian hyperedges, k=3, d=4
m5_<rho>_s<seed>     : {A,B,B',C} Gaussian with role tags, k=4, d=5
usage: python train_ch4.py --part i --nparts n
"""
import argparse, os, sys, math, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import gen

STEPS = int(os.environ.get("JDR_STEPS", 12000))
M5_R = 0.4


def data_mix(setting, N=20000):
    mt, _, _ = gen.truth(setting)
    X, _ = mt.sample(N)
    return X


def data_ring(rho, N=20000, d=4):
    C = torch.tensor(gen.sigma_k(3, rho), dtype=torch.float32, device=DEV)
    Lc = torch.linalg.cholesky(C + 1e-6 * torch.eye(3, device=DEV))
    return torch.einsum("ij,njd->nid", Lc, torch.randn(N, 3, d, device=DEV))


def m5_cov(rho, r=M5_R):
    return np.array([[1, r, r, r], [r, 1, rho, 0], [r, rho, 1, 0], [r, 0, 0, 1.0]])


def data_m5(rho, N=20000):
    C = torch.tensor(m5_cov(rho), dtype=torch.float32, device=DEV)
    ev, U = torch.linalg.eigh(C)
    Lc = U * ev.clamp(min=0).sqrt()
    val = (Lc @ torch.randn(4, N, device=DEV)).T  # (N,4)
    tags = 2.0 * torch.eye(4, device=DEV)[None].expand(N, 4, 4)
    return torch.cat([val[..., None], tags], -1)  # (N,4,5): [value, tag of A,B,B',C]


def jobs():
    J = []
    for s in range(3):
        for st in ["indep", "none", "low", "medium", "high"]:
            J.append((f"mix_{st}_s{s}", lambda st=st: data_mix(st), 256))
        for rho in [0.2, 0.0, -0.3]:
            J.append((f"ring_{rho}_s{s}", lambda rho=rho: data_ring(rho), 128))
        for rho in [0.0, 0.5, 0.9, 1.0]:
            J.append((f"m5_{rho}_s{s}", lambda rho=rho: data_m5(rho), 128))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    od = os.path.join(ROOT, "ckpt"); os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(ROOT, "logs", f"train_ch4_p{a.part}.log"), "a")
    for i, (name, dfn, h) in enumerate(jobs()):
        if i % a.nparts != a.part:
            continue
        path = os.path.join(od, name + ".pt")
        if os.path.exists(path):
            continue
        seed = int(name.split("_s")[-1])
        seed_all(seed)
        X = dfn()
        print("JOB", name, tuple(X.shape), file=logf, flush=True)
        model, info = train_denoiser(X, "x", steps=STEPS, h=h, seed=seed, logf=logf)
        torch.save({"state": model.state_dict(), "d": X.shape[-1], "h": h, "info": info}, path)
        print("DONE", name, info["train_time_s"], file=logf, flush=True)


def load(name):
    ck = torch.load(os.path.join(ROOT, "ckpt", name + ".pt"), map_location=DEV)
    m = SetDenoiser(ck["d"], ck["h"]).to(DEV)
    m.load_state_dict(ck["state"]); m.eval()
    return m
