"""M6 (Section 4.5): what the several valleys give, on the generated hypergraphs of M2.
(a) Does the variance pull single out ambiguous members?  Variance pulls at the
    filled-in features (gradient steps), summed over the hyperedges of each node; AUC for
    the members that are ambiguous by the true role posterior (max < 0.8), among masked
    nodes. Reference flag: the spread of the Langevin samples.
(b) Situation 1: predict the role of each node with the Bayes head p(role | complete
    features), (i) on the Langevin mean, (ii) averaged over Langevin samples, (iii) on the
    gradient-step point, (iv) on the Gaussian fit. Accuracy, NLL of the true role, and
    total variation to the true role posterior, on ambiguous and on all masked nodes.
(c) Valley weights with more Langevin chains (8 -> 32) and longer chains (1000 -> 3000).
usage: python m6_valleys.py part nparts"""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from exp_ch4 import *
part, nparts = int(sys.argv[1]), int(sys.argv[2])
OD = os.path.join(ROOT, "results", "ch4", "m6"); os.makedirs(OD, exist_ok=True)
m2r = json.load(open(os.path.join(OUT, "m2.json")))

def auc(score, y):
    y = y.bool(); r = score.argsort().argsort().float() + 1
    n1 = y.sum().item(); n0 = (~y).sum().item()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

def head(X, Ru, logprior):
    ll = -0.5 * torch.cdist(X, Ru) ** 2 / gen.S_IND ** 2 + logprior[None]
    return torch.softmax(ll, 1)

def pred_metrics(P, y, post, sel):
    P, y, post = P[sel], y[sel], post[sel]
    return {"acc": float((P.argmax(1) == y).float().mean()),
            "nll": float(-torch.log(P[torch.arange(len(y)), y].clamp(min=1e-6)).mean()),
            "tv_to_post": float(0.5 * (P - post).abs().sum(1).mean())}

jobs = [(st, s) for st in ["low", "medium", "high"] for s in SEEDS]
for i, (st, s) in enumerate(jobs):
    if i % nparts != part: continue
    path = os.path.join(OD, f"{st}_s{s}.json")
    if os.path.exists(path): continue
    mt, _, _ = gen.truth(st); model = load(f"mix_{st}_s{s}")
    Gt = gen.make_hypergraph(st, seed=200 + s)
    post, Ru, inv = true_role_posterior(Gt, mt)
    inv = torch.as_tensor(inv, device=DEV)
    y = inv[Gt["roles"]]
    freq = torch.bincount(y, minlength=Ru.shape[0]).float(); logprior = torch.log(freq / freq.sum() + 1e-9)
    amb = Gt["masked"] & (post.max(1).values < 0.8); msk = Gt["masked"]
    r2 = [r for r in m2r if r["setting"] == st and r["seed"] == s][0]
    tb, eb = r2["jdr_gd"]["t"], r2["jdr_gd"]["eta"]; sig = gen.SIG_OBS
    Xgd = rounds(model, Gt["Xo"], Gt["Wo"], sig, Gt["E"], t=tb, R=100, eta=eb, S=4, seed=s)
    Xm, Xs = langevin_multi(model, Gt, sig, tb, seed=s)
    seed_all(300 + s); Xtr, _ = mt.sample(20000); mu, C = gaussian_fit(Xtr)
    Xg, _ = gaussfit_solve(Gt, mu, C, sig)
    row = {"setting": st, "seed": s, "n_amb": int(amb.sum()), "n_masked": int(msk.sum())}
    g3 = torch.Generator(device=DEV); g3.manual_seed(11)
    E = Gt["E"]
    Z = tb * Xgd[E] + (1 - tb) * torch.randn(E.shape + (Xgd.shape[1],), device=DEV, generator=g3)
    vp = (diag_cov(model, Z, tb, True, probes=16) - diag_cov(model, Z, tb, False, probes=16)).sum(-1)
    node_vp = torch.zeros(Gt["n"], device=DEV).index_add_(0, E.reshape(-1), vp.reshape(-1))
    spread = Xs.var(0).sum(-1)
    row["auc_varpull"] = auc(node_vp[msk], amb[msk]); row["auc_langevin_spread"] = auc(spread[msk], amb[msk])
    Ps = torch.stack([head(x, Ru, logprior) for x in Xs]).mean(0)
    preds = {"langevin_mean": head(Xm, Ru, logprior), "langevin_avg": Ps,
             "gradient": head(Xgd, Ru, logprior), "gauss_fit": head(Xg, Ru, logprior), "ideal": post}
    for name, P in preds.items():
        row[name] = {"amb": pred_metrics(P, y, post, amb), "masked": pred_metrics(P, y, post, msk)}
    for tag, kw in [("chains8_R1000", dict(chains=8, R=1000)), ("chains32_R1000", dict(chains=32, R=1000)),
                    ("chains8_R3000", dict(chains=8, R=3000))]:
        Xm2, Xs2 = langevin_multi(model, Gt, sig, tb, seed=s, **kw)
        row["valley_" + tag] = metrics(Xm2, Gt, post, Ru, Xs=Xs2)["valley_tv"]
    save_json(row, path); print("DONE", st, s, json.dumps(row)[:400], flush=True)
    del model; torch.cuda.empty_cache()
