"""Section 3.4 follow-up: does the DDPM baseline still diverge at d=512 with other samplers?

Retrains JiT and DDPM once (d=512, N=2000, seed 0, same settings as exp_ch3) and measures
the conditional-mean error (mean of 16 conditional samples vs the true conditional mean,
divided by member variance) with:
  euler_t0=0.02 / 0.1 / 0.3 : probability-flow Euler from noise started at t0 (t0=0.02 is exp_ch3)
  ancestral                 : stochastic sampler, z_{t'} ~ q(z_{t'} | z_t, x_hat) for the Markov
                              process with the marginals N(t x, (1-t)^2)
  ancestral_clip            : same, x_hat clipped to the per-coordinate range of the training data
"""
import os, sys, json, math, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import exp_ch3 as E


@torch.no_grad()
def sample(model, X, steps=50, t0=0.02, mode="euler", lo=None, hi=None, n=16):
    B, k, d = X.shape
    ts = torch.linspace(t0, 1.0, steps + 1, device=DEV)
    out = []
    for _ in range(n):
        zA = torch.randn(B, d, device=DEV) * (1 - t0)
        for i in range(steps):
            t, tn = float(ts[i]), float(ts[i + 1])
            z = X.clone(); z[:, 0] = zA
            tt = torch.ones(B, k, device=DEV); tt[:, 0] = t
            xh = model.xhat(z, tt)[:, 0]
            if lo is not None:
                xh = torch.maximum(torch.minimum(xh, hi), lo)
            if mode == "euler":
                zA = zA + (tn - t) * (xh - zA) / (1 - t)
            else:
                if tn >= 1.0:
                    zA = xh; continue
                a = t / tn
                s2 = (1 - t) ** 2 - a ** 2 * (1 - tn) ** 2
                P = 1 / (1 - tn) ** 2 + a ** 2 / s2
                mu = (tn * xh / (1 - tn) ** 2 + a * zA / s2) / P
                zA = mu + torch.randn_like(zA) / math.sqrt(P)
        out.append(zA)
    return torch.stack(out)


if __name__ == "__main__":
    d, N, seed = 512, 2000, 0
    seed_all(2000 + seed)
    U = E.embed_mat(d)
    ctr, ptr = E.gen_curve(N); cte, pte = E.gen_curve(1000)
    Xtr = ctr @ U.T; Xte = cte @ U.T
    var = ((Xte[:, 0] - Xte[:, 0].mean(0)) ** 2).sum(-1).mean()
    mu = E.truth_curve(pte) @ U.T
    lo, hi = Xtr.reshape(-1, d).min(0).values, Xtr.reshape(-1, d).max(0).values
    res = {"d": d, "N": N, "seed": seed}
    for pred, name in [("x", "jit"), ("eps", "ddpm")]:
        model, _ = train_denoiser(Xtr, pred, steps=E.STEPS, seed=seed)
        for lab, kw in [("euler_t0=0.02", dict(t0=0.02)), ("euler_t0=0.1", dict(t0=0.1)), ("euler_t0=0.3", dict(t0=0.3)),
                        ("ancestral", dict(mode="anc")), ("ancestral_clip", dict(mode="anc", lo=lo, hi=hi))]:
            s = sample(model, Xte, **kw)
            res[f"{name}_{lab}"] = float(((s.mean(0) - mu) ** 2).sum(-1).mean() / var)
            print(name, lab, res[f"{name}_{lab}"], flush=True)
        del model; torch.cuda.empty_cache()
    save_json(res, os.path.join(ROOT, "results", "ch3", "34_sampler_check.json"))
