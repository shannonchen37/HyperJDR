"""Section 3.5 (whole-hyperedge JiT vs node-by-node JiT) and Section 3.4 (JiT vs DDPM).

usage: python exp_ch3.py --exp 35 --part 0 --nparts 3
Each (config, seed) job writes results/ch3/<exp>/<name>.json.
"""
import argparse, math, os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

K = 4
D0 = 8
STEPS = int(os.environ.get("JDR_STEPS", 15000))


def embed_mat(d, seed=1234):
    g = np.random.RandomState(seed + d)
    A = g.randn(d, D0)
    U, _ = np.linalg.qr(A)  # (d, D0) orthonormal columns
    return torch.tensor(U * math.sqrt(d / D0), dtype=torch.float32, device=DEV)


# ---------------------------------------------------------------- 3.5 data
def mixture_35():
    g = np.random.RandomState(7)
    R = {n: g.randn(D0) * 0.95 for n in "abcdDefghH"}
    s = 0.3
    types = [np.stack([R["a"], R["b"], R["c"], R["d"]]), np.stack([R["a"], R["b"], R["c"], R["D"]]),
             np.stack([R["e"], R["f"], R["g"], R["h"]]), np.stack([R["e"], R["f"], R["g"], R["H"]])]
    return MixtureTruth(types, [0.25] * 4, s), R


def gen_35(kind, N, rho=0.6):
    """Latent (N,K,D0) configurations and the latent truth object/None."""
    if kind == "indep":
        return torch.randn(N, K, D0, device=DEV)
    if kind == "gauss":
        c = torch.randn(N, 1, D0, device=DEV)
        return math.sqrt(rho) * c + math.sqrt(1 - rho) * torch.randn(N, K, D0, device=DEV)
    if kind == "mix":
        mt, _ = mixture_35()
        Z, _ = mt.sample(N)
        return Z
    raise ValueError


def truth_35(kind, ZO, rho=0.6):
    if kind == "indep":
        return torch.zeros(ZO.shape[0], D0, device=DEV)
    if kind == "gauss":
        return rho / (1 + (K - 2) * rho) * ZO.sum(1)
    mt, _ = mixture_35()
    return mt.cond_mean(ZO)


def run_35(kind, d, seed, logf):
    seed_all(1000 + seed)
    U = embed_mat(d)
    Ztr = gen_35(kind, 10000); Zte = gen_35(kind, 2000)
    Xtr = Ztr @ U.T; Xte = Zte @ U.T
    out = {"exp": "3.5", "kind": kind, "d": d, "seed": seed}
    mu_star = truth_35(kind, Zte[:, 1:]) @ U.T
    var = ((Xte[:, 0] - Xtr[:, 0].mean(0)) ** 2).sum(-1).mean()
    out["R2_true"] = float(((mu_star - mu_star.mean(0)) ** 2).sum(-1).mean() / var)
    for name, nbn in [("whole", False), ("node", True)]:
        model, info = train_denoiser(Xtr, "x", steps=STEPS, node_by_node=nbn, seed=seed, logf=logf)
        xh = cond_mean_query(model, Xte, 0, node_by_node=nbn)
        out[f"{name}_err"] = float(((xh - mu_star) ** 2).sum(-1).mean() / var)
        out[f"{name}_dep"] = float(((xh - xh.mean(0)) ** 2).sum(-1).mean() / var)  # spread of the prediction
        # sensitivity to co-members: same hidden member, co-members taken from another hyperedge
        Xsh = Xte.clone(); Xsh[:, 1:] = Xte[torch.roll(torch.arange(Xte.shape[0], device=DEV), 1), 1:]
        g1 = torch.Generator(device=DEV); g1.manual_seed(3); g2 = torch.Generator(device=DEV); g2.manual_seed(3)
        xa = cond_mean_query(model, Xte, 0, node_by_node=nbn, gen=g1)
        xb = cond_mean_query(model, Xsh, 0, node_by_node=nbn, gen=g2)
        mu_sh = truth_35(kind, Zte[torch.roll(torch.arange(Zte.shape[0], device=DEV), 1), 1:]) @ U.T
        out[f"{name}_comember_sens"] = float(((xa - xb) ** 2).sum(-1).mean() / var)
        out["true_comember_sens"] = float(((mu_star - mu_sh) ** 2).sum(-1).mean() / var)
        out[f"{name}_train_s"] = info["train_time_s"]
        if kind == "mix":
            mt, R = mixture_35()
            # held-out edges whose hidden member is in the ambiguous 4th role
            Zs, comp = mt.sample(6000)
            # keep components whose slot 0 is the role d/D/h/H (index 3 in its type)
            M0 = mt.M[comp, 0]
            amb = torch.stack([torch.tensor(R[n], device=DEV, dtype=torch.float32) for n in "dDhH"])
            isamb = (torch.cdist(M0, amb).min(1).values < 1e-4)
            Zs = Zs[isamb][:300]
            Xs = Zs @ U.T
            post = mt.cond_post(Zs[:, 1:])  # (B,C)
            roles = torch.stack([torch.tensor(R[n], device=DEV, dtype=torch.float32) for n in "abcdDefghH"])
            # true weights over roles for the hidden member
            role_of_comp = torch.cdist(mt.M1, roles).argmin(1)
            wtrue = torch.zeros(Zs.shape[0], len(roles), device=DEV).index_add_(1, role_of_comp, post)
            samp = cond_samples(model, Xs, 0, n=32, steps=50, node_by_node=nbn)  # (n,B,d)
            lat = samp @ U / (d / D0)  # back to latent coordinates
            dist = torch.cdist(lat.reshape(-1, D0), roles).reshape(32, -1, len(roles))
            near = dist.argmin(-1)
            onmode = (dist.min(-1).values < 2 * 0.3 * math.sqrt(D0)).float().mean()
            wemp = torch.zeros_like(wtrue)
            for j in range(len(roles)):
                wemp[:, j] = (near == j).float().mean(0)
            tv = 0.5 * (wemp - wtrue).abs().sum(1).mean()
            both = ((wemp * (wtrue > 0.2)).ge(0.2).sum(1) >= 2).float().mean()
            out[f"{name}_mix_onmode"] = float(onmode)
            out[f"{name}_mix_tv"] = float(tv)
            out[f"{name}_mix_bothmodes"] = float(both)
        del model
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- 3.4 data
SIG_DELTA = 0.25


def gen_curve(N):
    th = torch.rand(N, 1, device=DEV) * 2 * math.pi
    phi = th + SIG_DELTA * torch.randn(N, K, device=DEV)
    m = torch.arange(1, 5, device=DEV).float()
    c = torch.cat([torch.cos(phi[..., None] * m), torch.sin(phi[..., None] * m)], -1) * math.sqrt(2)
    return c, phi  # (N,K,8) unit variance per latent coordinate


def truth_curve(phi):
    """E[c(phi_A) | phi_B,phi_C,phi_D] with phi_A ~ N(mean phi_O, V)."""
    po = phi[:, 1:]
    ref = po[:, :1]
    po = ref + torch.remainder(po - ref + math.pi, 2 * math.pi) - math.pi
    mu = po.mean(1, keepdim=True)
    V = SIG_DELTA ** 2 * (1 + 1 / (K - 1))
    m = torch.arange(1, 5, device=DEV).float()
    damp = torch.exp(-m ** 2 * V / 2)
    return torch.cat([torch.cos(mu * m) * damp, torch.sin(mu * m) * damp], -1) * math.sqrt(2)


def run_34(d, N, seed, logf):
    seed_all(2000 + seed)
    U = embed_mat(d)
    ctr, ptr = gen_curve(N); cte, pte = gen_curve(2000)
    Xtr = ctr @ U.T; Xte = cte @ U.T
    var = ((Xte[:, 0] - Xte[:, 0].mean(0)) ** 2).sum(-1).mean()
    out = {"exp": "3.4", "d": d, "N": N, "seed": seed}
    mu_te = truth_curve(pte) @ U.T
    sub = torch.arange(min(N, 1000), device=DEV)
    mu_tr = truth_curve(ptr[sub]) @ U.T
    out["oracle_err_vs_sample"] = float(((Xte[:, 0] - mu_te) ** 2).sum(-1).mean() / var)
    for pred, name in [("x", "jit"), ("eps", "ddpm")]:
        model, info = train_denoiser(Xtr, pred, steps=STEPS, seed=seed, logf=logf)
        for split, X, mu in [("test", Xte, mu_te), ("train", Xtr[sub], mu_tr)]:
            xh = cond_mean_query(model, X, 0, t_q=1e-3)
            out[f"{name}_{split}_query"] = float(((xh - mu) ** 2).sum(-1).mean() / var)
            s = cond_samples(model, X, 0, n=16, steps=50)
            out[f"{name}_{split}_odemean"] = float(((s.mean(0) - mu) ** 2).sum(-1).mean() / var)
        out[f"{name}_train_s"] = info["train_time_s"]
        out[f"{name}_final_loss"] = info["loss_hist"][-1][1] if info["loss_hist"] else None
        del model
        torch.cuda.empty_cache()
    return out


def jobs(exp):
    J = []
    if exp == "35":
        for kind in ["indep", "gauss", "mix"]:
            for d in [8, 512]:
                for s in range(3):
                    J.append((f"{kind}_d{d}_s{s}", run_35, (kind, d, s)))
    else:
        for d, N in [(8, 2000), (64, 2000), (512, 2000), (512, 500), (512, 10000)]:
            for s in range(3):
                J.append((f"d{d}_N{N}_s{s}", run_34, (d, N, s)))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    od = os.path.join(ROOT, "results", "ch3", a.exp)
    os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(ROOT, "logs", f"ch3_{a.exp}_p{a.part}.log"), "a")
    for i, (name, fn, args) in enumerate(jobs(a.exp)):
        if i % a.nparts != a.part:
            continue
        path = os.path.join(od, name + ".json")
        if os.path.exists(path):
            continue
        print("JOB", name, file=logf, flush=True)
        res = fn(*args, logf)
        save_json(res, path)
        print("DONE", name, json.dumps(res), file=logf, flush=True)
