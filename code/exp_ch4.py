"""Appendix E experiments (formerly Section 4.7): M1-M5, T1-T4, A1-A4.

usage: python exp_ch4.py <name> [<name> ...]   (names: m1 m2 m3 m4 m5 t1 t2 t3 t4 a1 a2 a3 a4)
Writes results/ch4/<name>.json. M3 reads results of M2 (run m2 first).
"""
import os, sys, math, json, time, itertools
import numpy as np
import torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import gen
from train_ch4 import load, data_mix, data_m5, m5_cov, M5_R

OUT = os.path.join(ROOT, "results", "ch4")
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
SETTINGS = ["none", "low", "medium", "high"]


def T(a, dt=torch.float32):
    return torch.as_tensor(a, dtype=dt, device=DEV)


# ============================================================================
# Inference engine
# ============================================================================
@torch.no_grad()
def learned_forces(model, X, E, t, S=4, gen_=None, chunk=20000):
    """Prior score and summed hyperedge forces at X (feature units).
    force_{e,i} = g_{e,i} / v with v = ((1-t)/t)^2, the score of the level-t
    smoothed density in feature units (= t/(1-t)^2 g wrt z, times t)."""
    n, d = X.shape
    v = ((1 - t) / t) ** 2
    prior = torch.zeros_like(X); hyp = torch.zeros_like(X)
    for _ in range(S):
        eps = torch.randn(X.shape, device=DEV, generator=gen_)
        Z = t * X + (1 - t) * eps
        Di = model.xhat(Z[:, None], torch.full((n, 1), t, device=DEV))[:, 0]
        prior += Di - Z / t
        for c0 in range(0, E.shape[0], chunk):
            Ec = E[c0:c0 + chunk]
            Dj = model.xhat(Z[Ec], torch.full(Ec.shape, t, device=DEV))
            g = Dj - Di[Ec]
            hyp.index_add_(0, Ec.reshape(-1), g.reshape(-1, d))
    return prior / (S * v), hyp / (S * v)


@torch.no_grad()
def rounds(model, Xo, Wo, sigma, E, t=0.7, R=100, eta=0.03, mode="gd", S=4, beta=0.0,
           spring=True, use_prior=True, use_hyp=True, langevin_burn=None, thin=10, t_sched=None,
           seed=0, record=None, X0=None):
    """Rounds of Section 4.3. mode: gd | hb (heavy ball) | langevin.
    Returns final X (gd/hb) or (mean, samples) for langevin."""
    gen_ = torch.Generator(device=DEV); gen_.manual_seed(seed)
    X = (Xo.clone() if X0 is None else X0.clone()); Xprev = X.clone()
    samples = []
    for r in range(R):
        tt = t if t_sched is None else t_sched(r, R)
        pr, hy = learned_forces(model, X, E, tt, S, gen_)
        grad = -(pr if use_prior else 0) - (hy if use_hyp else 0)
        if spring:
            grad = grad + Wo / sigma ** 2 * (X - Xo)
        if mode == "langevin":
            X = X - eta * grad + math.sqrt(2 * eta) * torch.randn(X.shape, device=DEV, generator=gen_)
            if r >= langevin_burn and (r - langevin_burn) % thin == 0:
                samples.append(X.clone())
        else:
            Xn = X - eta * grad + beta * (X - Xprev)
            Xprev = X; X = Xn
        if record is not None:
            record(r, X)
        if not torch.isfinite(X).all():
            break
    if mode == "langevin":
        Sx = torch.stack(samples)
        return Sx.mean(0), Sx
    return X


# ============================================================================
# Helpers for the generated role hypergraphs
# ============================================================================
def unique_roles(R):
    U, inv = [], []
    for r in R:
        for j, u in enumerate(U):
            if torch.norm(r - u) < 1e-5:
                inv.append(j); break
        else:
            U.append(r); inv.append(len(U) - 1)
    return torch.stack(U), torch.tensor(inv, device=DEV)


def true_role_posterior(G, mt):
    """P(role_v | own observation, complete features of co-members), product over hyperedges."""
    Ru, inv = unique_roles(G["R"])
    nR = Ru.shape[0]
    role0 = torch.cdist(mt.M1, Ru).argmin(1)  # role of slot 0 of each component
    logpi = torch.stack([torch.logsumexp(mt.logw[role0 == r], 0) for r in range(nR)])
    Xo, Wo, Xc, E = G["Xo"], G["Wo"], G["Xc"], G["E"]
    var = gen.S_IND ** 2 + gen.SIG_OBS ** 2
    obs = -0.5 * (Wo[:, None] * (Xo[:, None] - Ru[None]) ** 2).sum(-1) / var  # (n,nR)
    lp = logpi[None] + obs
    m, k = E.shape
    for pos in range(k):
        others = [j for j in range(k) if j != pos]
        XO = Xc[E[:, others]]  # (m,k-1,d)
        ll = mt._lognorm(XO[:, None], mt.M[None, :, 1:], mt.s ** 2).sum(-1) + mt.logw  # (m,C)
        lr = torch.stack([torch.logsumexp(ll[:, role0 == r], 1) for r in range(nR)], 1) - logpi[None]
        lp.index_add_(0, E[:, pos], lr)
    return torch.softmax(lp, 1), Ru, inv


def role_dist_of(Xs, Ru):
    """Xs (S,n,d) samples or (n,d) point -> distribution over unique roles (n,nR)."""
    if Xs.dim() == 2:
        Xs = Xs[None]
    near = torch.cdist(Xs.reshape(-1, Xs.shape[-1]), Ru).argmin(1).reshape(Xs.shape[0], -1)
    return torch.stack([(near == r).float().mean(0) for r in range(Ru.shape[0])], 1)


def metrics(Xh, G, post, Ru, Xs=None):
    Xc, E = G["Xc"], G["E"]
    nmse = float(((Xh - Xc) ** 2).sum() / ((Xc - Xc.mean(0)) ** 2).sum())
    pd = lambda X: torch.stack([(X[E[:, a]] - X[E[:, b]]).norm(dim=-1) for a, b in [(0, 1), (0, 2), (1, 2)]]).mean()
    keep = float(pd(Xh) / pd(Xc))
    amb = G["masked"] & (post.max(1).values < 0.8)
    wd = role_dist_of(Xs if Xs is not None else Xh, Ru)
    tv = float(0.5 * (wd[amb] - post[amb]).abs().sum(1).mean()) if amb.any() else float("nan")
    visited = float((wd[amb] >= 0.1).sum(1).float().mean()) if amb.any() else float("nan")
    return {"nmse": nmse, "diff_kept": keep, "valley_tv": tv, "valleys_visited": visited, "n_amb": int(amb.sum())}


def langevin_multi(model, G, sigma, t_final, chains=8, R=1000, eta=0.01, t_start=0.3, anneal_frac=0.6, thin=15, seed=0):
    """Several Langevin chains; the noise level is raised from t_start to t_final over
    the first anneal_frac of the steps (annealing, Sections 4.3 and 4.5), then samples
    are collected at t_final. Returns posterior mean (n,d) and samples (S,n,d)."""
    n = G["n"]
    Xo = G["Xo"].repeat(chains, 1); Wo = G["Wo"].repeat(chains, 1)
    E = torch.cat([G["E"] + c * n for c in range(chains)])
    Ra = int(anneal_frac * R)
    sched = lambda r, R_: t_start + (t_final - t_start) * min(1.0, r / max(Ra - 1, 1))
    _, Xs = rounds(model, Xo, Wo, sigma, E, R=R, eta=eta, S=1, mode="langevin", langevin_burn=Ra,
                   thin=thin, t_sched=sched, seed=seed)
    Xs = Xs.reshape(Xs.shape[0], chains, n, -1).reshape(-1, n, Xs.shape[-1])
    return Xs.mean(0), Xs


def oracle_post_mean(G, post, Ru):
    """Reference ceiling: true posterior mean of each node given its own observation and
    the complete features of its co-members (role posterior from true_role_posterior)."""
    s2, o2 = gen.S_IND ** 2, gen.SIG_OBS ** 2
    W = G["Wo"]
    obs_part = (G["Xo"][:, None] / o2 + Ru[None] / s2) / (1 / o2 + 1 / s2)
    mean_r = W[:, None] * obs_part + (1 - W[:, None]) * Ru[None]
    return (post[..., None] * mean_r).sum(1)


def incidence_dense(n, E):
    m = E.shape[0]
    H = torch.zeros(n, m, device=DEV)
    H[E.reshape(-1), torch.arange(m, device=DEV).repeat_interleave(E.shape[1])] = 1
    return H


def ridge(F, Y, lam=1e-2):
    F1 = torch.cat([F, torch.ones(F.shape[0], 1, device=DEV)], 1)
    A = F1.T @ F1
    A += lam * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], device=DEV)
    return torch.linalg.solve(A, F1.T @ Y)


def apply_ridge(F, W):
    return torch.cat([F, torch.ones(F.shape[0], 1, device=DEV)], 1) @ W


def fill_masked(G, ref_mean):
    return G["Xo"] + (1 - G["Wo"]) * ref_mean


# ---------------------------------------------------------------- baselines
def hgnn_feats(G, mean_obs, L):
    H = incidence_dense(G["n"], G["E"])
    Dv = H.sum(1).clamp(min=1); De = H.sum(0)
    Xf = fill_masked(G, mean_obs)
    Y = Xf
    for _ in range(L):
        Y = (H @ ((H.T @ Y) / De[:, None])) / Dv[:, None]
    return torch.cat([Xf, Y], 1)


def phenom_solve(G, mean_obs, l1, l2, sigma):
    n, d = G["n"], G["Xo"].shape[1]
    H = incidence_dense(n, G["E"])
    A = H @ H.T; A.fill_diagonal_(0)
    Lc = torch.diag(A.sum(1)) - A
    k = G["E"].shape[1]
    Ls = torch.diag(H.sum(1)) - (H @ H.T) / k  # sum_e (I_e - 11^T/k)
    Xf = fill_masked(G, mean_obs)
    out = torch.zeros_like(Xf)
    for j in range(d):
        w = G["Wo"][:, j] / sigma ** 2
        Am = torch.diag(w + 1e-3) + l1 * Lc + l2 * Ls
        out[:, j] = torch.linalg.solve(Am, w * Xf[:, j] + 1e-3 * mean_obs[j])
    return out


def gaussfit_solve(G, mu, C, sigma, k=3):
    """Minimize the energy with Gaussian factors fitted to the training hyperedges."""
    n, d = G["n"], G["Xo"].shape[1]
    C = C.double(); mu = mu.double()
    Pk = torch.linalg.inv(C)
    C1 = C[:d, :d]; mu1 = mu[:d]; P1 = torch.linalg.inv(C1)
    N = n * d
    Hm = torch.zeros(N, N, dtype=torch.float64, device=DEV)
    b = torch.zeros(N, dtype=torch.float64, device=DEV)
    w = (G["Wo"] / sigma ** 2).double().reshape(-1)
    Hm += torch.diag(w); b += w * G["Xo"].double().reshape(-1)
    node_idx = lambda v: (v[:, None] * d + torch.arange(d, device=DEV)[None])  # (.,d)
    allv = torch.arange(n, device=DEV)
    deg = torch.bincount(G["E"].reshape(-1), minlength=n).double()
    # node terms: (1 - deg) * P1 (the factor divides the marginals of its members)
    for v0 in range(0, n, 200):
        vv = allv[v0:v0 + 200]
        idx = node_idx(vv)
        for a, v in enumerate(vv):
            ii = idx[a]
            Hm[ii[:, None], ii[None]] += (1 - deg[v]) * P1
            b[ii] += (1 - deg[v]) * (P1 @ mu1)
    Pkmu = Pk @ mu
    for e in G["E"]:
        ii = node_idx(e).reshape(-1)
        Hm[ii[:, None], ii[None]] += Pk
        b[ii] += Pkmu
    x = torch.linalg.solve(Hm, b)
    ev_min = float(torch.linalg.eigvalsh(Hm)[0]) if N <= 12000 else float("nan")
    return x.float().reshape(n, d), ev_min


@torch.no_grad()
def internal_feats(model, G, t):
    Z = t * G["Xo"]
    n, d = Z.shape
    E = G["E"]
    _, hj = model(Z[E], torch.full(E.shape, t, device=DEV), return_hidden=True)
    _, hi = model(Z[:, None], torch.full((n, 1), t, device=DEV), return_hidden=True)
    h = hj.shape[-1]
    agg = torch.zeros(n, h, device=DEV).index_add_(0, E.reshape(-1), hj.reshape(-1, h))
    deg = torch.bincount(E.reshape(-1), minlength=n).clamp(min=1).float()
    return torch.cat([G["Xo"], G["Wo"], agg / deg[:, None], hi[:, 0]], 1).detach()


# ============================================================================
# M2 (and data for M3): final representations of all methods
# ============================================================================
def m2():
    res = []
    for st in SETTINGS:
        mt, _, _ = gen.truth(st)
        for s in SEEDS:
            model = load(f"mix_{st}_s{s}")
            Gv = gen.make_hypergraph(st, seed=100 + s); Gt = gen.make_hypergraph(st, seed=200 + s)
            post_t, Ru, _ = true_role_posterior(Gt, mt)
            mean_obs = (Gv["Xo"].sum(0) / Gv["Wo"].sum(0))
            sig = gen.SIG_OBS
            row = {"setting": st, "seed": s}
            # mean aggregation (HGNN) + trained linear read-out, depth on validation
            best = None
            for L in [1, 2, 4]:
                W = ridge(hgnn_feats(Gv, mean_obs, L), Gv["Xc"])
                e = float(((apply_ridge(hgnn_feats(Gv, mean_obs, L), W) - Gv["Xc"]) ** 2).mean())
                if best is None or e < best[0]:
                    best = (e, L, W)
            Xh = apply_ridge(hgnn_feats(Gt, mean_obs, best[1]), best[2])
            row["mean_agg"] = metrics(Xh, Gt, post_t, Ru); row["mean_agg"]["L"] = best[1]
            # linear Gaussian fit
            seed_all(300 + s)
            Xtr, _ = mt.sample(20000)
            mu, C = gaussian_fit(Xtr)
            Xh, evmin = gaussfit_solve(Gt, mu, C, sig)
            row["gauss_fit"] = metrics(Xh, Gt, post_t, Ru); row["gauss_fit"]["H_min_eig"] = evmin
            # hand-designed energy (PhenomNN spirit): clique + star Laplacians, tuned on validation
            best = None
            for l1 in [0, 0.03, 0.1, 0.3, 1.0]:
                for l2 in [0, 0.1, 0.3, 1.0, 3.0]:
                    e = float(((phenom_solve(Gv, mean_obs, l1, l2, sig) - Gv["Xc"]) ** 2).mean())
                    if best is None or e < best[0]:
                        best = (e, l1, l2)
            Xh = phenom_solve(Gt, mean_obs, best[1], best[2], sig)
            row["phenom"] = metrics(Xh, Gt, post_t, Ru); row["phenom"].update({"l1": best[1], "l2": best[2]})
            # HyperJDR gradient steps: t and eta on validation
            best = None
            for t in [0.3, 0.5, 0.7, 0.85]:
                for eta in [0.02, 0.05]:
                    Xh = rounds(model, Gv["Xo"], Gv["Wo"], sig, Gv["E"], t=t, R=100, eta=eta, S=4, seed=s)
                    e = float(((Xh - Gv["Xc"]) ** 2).mean()) if torch.isfinite(Xh).all() else 1e9
                    if best is None or e < best[0]:
                        best = (e, t, eta)
            tb, eb = best[1], best[2]
            Xh = rounds(model, Gt["Xo"], Gt["Wo"], sig, Gt["E"], t=tb, R=100, eta=eb, S=4, seed=s)
            row["jdr_gd"] = metrics(Xh, Gt, post_t, Ru); row["jdr_gd"].update({"t": tb, "eta": eb})
            # HyperJDR Langevin
            Xm, Xs = rounds(model, Gt["Xo"], Gt["Wo"], sig, Gt["E"], t=tb, R=1000, eta=0.01, S=1,
                            mode="langevin", langevin_burn=400, thin=15, seed=s)
            row["jdr_langevin_fixed_t"] = metrics(Xm, Gt, post_t, Ru, Xs=Xs)
            Xm, Xs = langevin_multi(model, Gt, sig, tb, seed=s)
            row["jdr_langevin"] = metrics(Xm, Gt, post_t, Ru, Xs=Xs)
            row["oracle_post_mean"] = metrics(oracle_post_mean(Gt, post_t, Ru), Gt, post_t, Ru, Xs=None)
            row["oracle_post_mean"]["valley_tv"] = 0.0
            # point metrics of the Langevin mean (valley metrics use the samples)
            # denoiser internal states + trained linear read-out (reference)
            Fv = internal_feats(model, Gv, tb); W = ridge(Fv, Gv["Xc"])
            Xh = apply_ridge(internal_feats(model, Gt, tb), W)
            row["internal"] = metrics(Xh, Gt, post_t, Ru)
            # observations alone, for scale
            row["observed"] = metrics(fill_masked(Gt, mean_obs), Gt, post_t, Ru)
            res.append(row)
            print(st, s, {k: (v["nmse"] if isinstance(v, dict) else v) for k, v in row.items()}, flush=True)
            save_json(res, os.path.join(OUT, "m2.json"))
            del model; torch.cuda.empty_cache()
    return res


# ============================================================================
# M1 + A1: pulls
# ============================================================================
@torch.no_grad()
def pulls_matched(model, mt, X, E, t, S=16, seed=0):
    """Learned and true pulls with matched noise; node noise shared across hyperedges."""
    g_ = torch.Generator(device=DEV); g_.manual_seed(seed)
    n, d = X.shape
    gl = torch.zeros(E.shape[0], E.shape[1], d, device=DEV); gt = torch.zeros_like(gl); gc = torch.zeros_like(gl)
    gain_l = 0.0
    for _ in range(S):
        Z = t * X + (1 - t) * torch.randn(X.shape, device=DEV, generator=g_)
        Dj, Di = joint_and_ind(model, Z[E], t)
        gl += Dj - Di
        Tj, Ti = mt.noisy_post_mean(Z[E], t)
        gt += Tj - Ti
        # "true change": E[x_i | clean co-members] - own estimate E[x_i | z_i]
        for pos in range(E.shape[1]):
            others = [j for j in range(E.shape[1]) if j != pos]
            gc[:, pos] += mt.cond_mean(X[E[:, others]]) - Ti[:, pos]
    return gl / S, gt / S, gc / S


def cos_rows(a, b):
    a = a.reshape(-1, a.shape[-1]); b = b.reshape(-1, b.shape[-1])
    c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)
    glob = float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
    return float(c.mean()), glob


def pointwise_info(mt, X, E):
    out = []
    for pos in range(E.shape[1]):
        others = [j for j in range(E.shape[1]) if j != pos]
        Xe = X[E[:, [pos] + others]]
        lj = mt.log_marg(Xe, [0, 1, 2]); lo = mt.log_marg(Xe[:, 1:], [1, 2]); li = mt.log_marg(Xe[:, :1], [0])
        out.append(lj - lo - li)
    return torch.stack(out, 1)  # (m,k)


def m1(ts=(0.3, 0.5, 0.7)):
    res = []
    for st, t in [(a, b) for a in ["indep"] + SETTINGS for b in ts]:
        mt, _, _ = gen.truth(st)
        for s in SEEDS:
            model = load(f"mix_{st}_s{s}")
            G = gen.make_hypergraph(st, seed=200 + s)
            X, E = G["Xc"], G["E"]
            gl, gt, gc = pulls_matched(model, mt, X, E, t, S=16, seed=s)
            row = {"setting": st, "seed": s, "t": t}
            row["cos_true_pull_mean"], row["cos_true_pull_global"] = cos_rows(gl, gt)
            row["cos_true_change_mean"], row["cos_true_change_global"] = cos_rows(gl, gc)
            row["pull_sq"] = float((gl ** 2).sum(-1).mean()); row["true_pull_sq"] = float((gt ** 2).sum(-1).mean())
            # variance pull (second-order Tweedie, Hutchinson probes) vs the exact mixture value
            g3 = torch.Generator(device=DEV); g3.manual_seed(11)
            Z = t * X[E] + (1 - t) * torch.randn(E.shape + (X.shape[1],), device=DEV, generator=g3)
            vl = (diag_cov(model, Z, t, True, probes=16) - diag_cov(model, Z, t, False, probes=16)).sum(-1)
            Vj, Vi = mt.noisy_post_var(Z, t); vt = (Vj - Vi).sum(-1)
            row["varpull_learned_mean"] = float(vl.mean()); row["varpull_true_mean"] = float(vt.mean())
            row["varpull_pearson"] = float(torch.corrcoef(torch.stack([vl.reshape(-1), vt.reshape(-1)]))[0, 1])
            row["varpull_frac_nonneg_true"] = float((vt > -1e-3).float().mean())
            pinfo = pointwise_info(mt, X, E)
            row["mean_info_nats"] = float(pinfo.mean())
            row["spearman_pullnorm_pointinfo"] = float(spearmanr(gl.norm(dim=-1).reshape(-1).cpu(), pinfo.reshape(-1).cpu())[0])
            # pulls one node receives from different hyperedges
            inc_v = E.reshape(-1); gflat = gl.reshape(-1, gl.shape[-1]); tflat = gt.reshape(-1, gt.shape[-1])
            diffs, tdiffs = [], []
            for v in range(G["n"]):
                ii = (inc_v == v).nonzero().flatten()
                if len(ii) >= 2:
                    diffs.append((gflat[ii[0]] - gflat[ii[1]]).norm()); tdiffs.append((tflat[ii[0]] - tflat[ii[1]]).norm())
            mn = gl.norm(dim=-1).mean()
            row["between_hyperedge_diff_rel"] = float(torch.stack(diffs).mean() / mn) if diffs else float("nan")
            row["true_between_hyperedge_diff_rel"] = float(torch.stack(tdiffs).mean() / gt.norm(dim=-1).mean()) if diffs else float("nan")
            # shuffled co-members: keep member i, replace co-members by random nodes
            g_ = torch.Generator(device=DEV); g_.manual_seed(99 + s)
            Es = E.clone()
            Es[:, 1:] = torch.randint(0, G["n"], (E.shape[0], E.shape[1] - 1), device=DEV, generator=g_)
            gls, gts, _ = pulls_matched(model, mt, X, Es, t, S=16, seed=s)
            row["shuffled_pull_norm_ratio"] = float(gls[:, 0].norm(dim=-1).mean() / gl[:, 0].norm(dim=-1).mean())
            # recovery gain identity E||x-Dind||^2 - E||x-Djoint||^2 (= E||g||^2 at the optimum)
            for name, EE in [("real", E), ("shuffled", Es)]:
                gains = []
                g2 = torch.Generator(device=DEV); g2.manual_seed(5)
                for _ in range(8):
                    Z = t * X + (1 - t) * torch.randn(X.shape, device=DEV, generator=g2)
                    Dj, Di = joint_and_ind(model, Z[EE], t)
                    x0 = X[EE[:, 0]]
                    gains.append(((x0 - Di[:, 0]) ** 2).sum(-1).mean() - ((x0 - Dj[:, 0]) ** 2).sum(-1).mean())
                row[f"recovery_gain_{name}"] = float(torch.stack(gains).mean())
            res.append(row)
            print(row, flush=True)
            del model
    # size of the pull vs information, across settings
    agg, sp = {}, {}
    for t in ts:
        for st in ["indep"] + SETTINGS:
            rr = [r for r in res if r["setting"] == st and r["t"] == t]
            agg[f"{st}@{t}"] = {"pull_sq": np.mean([r["pull_sq"] for r in rr]), "info": np.mean([r["mean_info_nats"] for r in rr])}
        keys = [f"{st}@{t}" for st in ["indep"] + SETTINGS]
        sp[str(t)] = float(spearmanr([agg[k]["pull_sq"] for k in keys], [agg[k]["info"] for k in keys])[0])
    out = {"rows": res, "by_setting": agg, "spearman_across_settings": sp}
    save_json(out, os.path.join(OUT, "m1.json"))
    return out


def a1():
    """Independent members: pulls ~ 0, filled-in ~ own-estimate-only result."""
    mt, _, _ = gen.truth("indep")
    res = []
    for s in SEEDS:
        model = load(f"mix_indep_s{s}")
        G = gen.make_hypergraph("indep", seed=200 + s)
        gl, gt, _ = pulls_matched(model, mt, G["Xc"], G["E"], 0.7, S=16, seed=s)
        var = float(((G["Xc"] - G["Xc"].mean(0)) ** 2).sum(-1).mean())
        full = rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=100, eta=0.03, S=4, seed=s)
        own = rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=100, eta=0.03, S=4, seed=s, use_hyp=False)
        moved = float(((own - G["Xo"]) ** 2).sum(-1).mean())
        row = {"seed": s, "pull_sq_rel_to_member_var": float((gl ** 2).sum(-1).mean()) / var,
               "true_pull_sq_rel": float((gt ** 2).sum(-1).mean()) / var,
               "filled_vs_own_sq": float(((full - own) ** 2).sum(-1).mean()),
               "own_vs_obs_sq": moved,
               "filled_vs_own_rel": float(((full - own) ** 2).sum(-1).mean()) / moved}
        # contrast: same quantities with the most dependent setting
        res.append(row); print(row, flush=True)
    save_json(res, os.path.join(OUT, "a1.json"))
    return res


# ============================================================================
# M3: measuring non-Gaussian dependence + profile
# ============================================================================
def entropies_true(mt, N=20000):
    X, _ = mt.sample(N)
    H3 = -float(mt.log_marg(X, [0, 1, 2]).mean())
    H2 = -float(mt.log_marg(X[:, :2], [0, 1]).mean())
    H1 = -float(mt.log_marg(X[:, :1], [0]).mean())
    TC = 3 * H1 - H3
    Om = 3 * H1 + H3 - 3 * H2  # k=3: sum H(X_i) + (k-2) H(X) - sum H(X_-i)
    return TC, Om


def gauss_entropy(C):
    p = C.shape[0]
    return 0.5 * float(torch.logdet(2 * math.pi * math.e * C))


def m3():
    m2r = json.load(open(os.path.join(OUT, "m2.json")))
    res = []
    for st in SETTINGS:
        mt, _, _ = gen.truth(st)
        for s in SEEDS:
            model = load(f"mix_{st}_s{s}")
            seed_all(400 + s)
            Xtr, _ = mt.sample(20000); Xte, _ = mt.sample(4000)
            mu, C = gaussian_fit(Xtr)
            k, d = 3, gen.D
            xa = Xte[:, 0]
            eps0 = float(((xa - Xtr[:, 0].mean(0)) ** 2).sum(-1).mean())
            elin = float(((xa - gauss_cond_mean(mu, C, Xte[:, 1:], k, d)) ** 2).sum(-1).mean())
            ej_true = float(((xa - mt.cond_mean(Xte[:, 1:])) ** 2).sum(-1).mean())
            ej_l = float(((xa - cond_mean_query(model, Xte, 0)) ** 2).sum(-1).mean())
            row = {"setting": st, "seed": s, "eps0": eps0, "eps_lin": elin, "eps_joint_true": ej_true,
                   "eps_joint_learned": ej_l,
                   "gauss_gap_true": (elin - ej_true) / eps0, "gauss_gap_learned": (elin - ej_l) / eps0,
                   "R2_true": 1 - ej_true / eps0, "R2_learned": 1 - ej_l / eps0,
                   "gamma_true": (elin - ej_true) / max(eps0 - ej_true, 1e-9),
                   "gamma_learned": (elin - ej_l) / max(eps0 - ej_l, 1e-9)}
            TC, Om = entropies_true(mt)
            row["TC_true"], row["Omega_true"] = TC, Om
            Cd = C.double()
            H3 = gauss_entropy(Cd); H1 = gauss_entropy(Cd[:d, :d]); H2 = gauss_entropy(Cd[:2 * d, :2 * d])
            row["TC_gaussfit"] = 3 * H1 - H3; row["Omega_gaussfit"] = 3 * H1 + H3 - 3 * H2
            # learned density read-out: TC estimate and held-out vs shuffled density gap
            Xh = Xte[:500]
            perm = [torch.randperm(500, device=DEV) for _ in range(3)]
            Xsh = torch.stack([Xh[perm[j], j] for j in range(3)], 1)
            te = 0.9
            lp3 = log_density(model, Xh, t_end=te); lp3s = log_density(model, Xsh, t_end=te)
            lp1 = sum(log_density(model, Xh[:, j:j + 1], t_end=te) for j in range(3))
            row["TC_learned"] = float((lp3 - lp1).mean())
            row["density_gap_heldout_vs_shuffled"] = float(lp3.mean() - lp3s.mean())
            # the same estimators with the exact density of the equally smoothed true mixture
            ms_ = mt.smoothed(te)
            tl3 = ms_.log_marg(Xh, [0, 1, 2]); tl3s = ms_.log_marg(Xsh, [0, 1, 2])
            tl1 = sum(ms_.log_marg(Xh[:, j:j + 1], [0]) for j in range(3))
            row["TC_true_same_estimator"] = float((tl3 - tl1).mean())
            row["density_gap_true"] = float(tl3.mean() - tl3s.mean())
            row["logp3_err_mean"] = float((lp3 - (tl3 - 48 * math.log(te))).mean())
            row["logp3_err_sd"] = float((lp3 - (tl3 - 48 * math.log(te))).std())
            m2row = [r for r in m2r if r["setting"] == st and r["seed"] == s][0]
            row["valleys_visited"] = m2row["jdr_langevin"]["valleys_visited"]
            row["gain_over_gaussfit_gd"] = m2row["gauss_fit"]["nmse"] - m2row["jdr_gd"]["nmse"]
            row["gain_over_gaussfit_langevin"] = m2row["gauss_fit"]["nmse"] - m2row["jdr_langevin"]["nmse"]
            res.append(row); print(row, flush=True)
            save_json(res, os.path.join(OUT, "m3.json"))
            del model; torch.cuda.empty_cache()
    return res


# ============================================================================
# M4: cost and convergence rate
# ============================================================================
def heavy_ball_params(m, L):
    eta = 4 / (math.sqrt(L) + math.sqrt(m)) ** 2
    beta = ((math.sqrt(L / m) - 1) / (math.sqrt(L / m) + 1)) ** 2
    return eta, beta


def rounds_to_tol(H, b, x0, eta, beta=0.0, tol=1e-6, maxit=200000):
    xs = torch.linalg.solve(H, b)
    x, xp = x0.clone(), x0.clone()
    e0 = (x0 - xs).norm()
    for r in range(1, maxit + 1):
        xn = x - eta * (H @ x - b) + beta * (x - xp)
        xp, x = x, xn
        if (x - xs).norm() / e0 < tol:
            return r
    return maxit


def m4():
    out = {"convergence": [], "cost": []}
    # --- convergence rate on the Gaussian ring, kappa set through sigma and rho
    n = 200
    Lr = gen.ring(n)
    for rho in [0.2, 0.1]:
        Q = torch.tensor(gen.gauss_Q(n, Lr, rho), dtype=torch.float64, device=DEV)
        ev = torch.linalg.eigvalsh(Q)
        for sigma in [0.3, 1, 3, 10, 30, 100]:
            H = torch.eye(n, dtype=torch.float64, device=DEV) / sigma ** 2 + Q
            m_, L_ = float(ev[0] + 1 / sigma ** 2), float(ev[-1] + 1 / sigma ** 2)
            kappa = L_ / m_
            g_ = torch.Generator(device=DEV); g_.manual_seed(0)
            x = torch.randn(n, dtype=torch.float64, device=DEV, generator=g_)
            b = x / sigma ** 2
            r_gd = rounds_to_tol(H, b, x, 2 / (m_ + L_))
            eta, beta = heavy_ball_params(m_, L_)
            r_hb = rounds_to_tol(H, b, x, eta, beta)
            out["convergence"].append({"rho": rho, "sigma": sigma, "kappa": kappa, "rounds_gd": r_gd, "rounds_hb": r_hb})
            print(out["convergence"][-1], flush=True)
    K = np.array([c["kappa"] for c in out["convergence"]])
    sl = lambda key: float(np.polyfit(np.log(K), np.log([c[key] for c in out["convergence"]]), 1)[0])
    out["slope_gd"], out["slope_hb"] = sl("rounds_gd"), sl("rounds_hb")
    # --- learned forces: rounds to tolerance with frozen noise (deterministic map)
    model = load("mix_low_s0")
    G = gen.make_hypergraph("low", seed=200)

    def run_det(eta, beta, R):
        X = G["Xo"].clone(); Xp = X.clone(); traj = []
        for r in range(R):
            pr, hy = learned_forces(model, X, G["E"], 0.7, S=1, gen_=torch.Generator(device=DEV).manual_seed(0))
            grad = -pr - hy + G["Wo"] / gen.SIG_OBS ** 2 * (X - G["Xo"])
            Xn = X - eta * grad + beta * (X - Xp); Xp, X = X, Xn
            traj.append(X.clone())
        return traj
    ref = run_det(0.02, 0.0, 3000)[-1]
    for name, eta, beta in [("gd", 0.02, 0.0), ("hb", 0.02, 0.8)]:
        traj = run_det(eta, beta, 1500)
        e0 = (G["Xo"] - ref).norm()
        errs = [float((x - ref).norm() / e0) for x in traj]
        r3 = next((i + 1 for i, e in enumerate(errs) if e < 1e-3), None)
        out[f"learned_rounds_to_1e-3_{name}"] = r3
        out[f"learned_final_err_{name}"] = errs[-1]
    # --- cost table
    model = load("mix_high_s0")

    def timed(G, R, S=4, mode="gd"):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=R, eta=0.02, S=S,
               beta=(0.8 if mode == "hb" else 0.0))
        torch.cuda.synchronize()
        return time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 20

    def hgnn_time(G, reps=20):
        n, d = G["Xo"].shape
        m = G["E"].shape[0]
        idx = torch.stack([G["E"].reshape(-1), torch.arange(m, device=DEV).repeat_interleave(G["E"].shape[1])])
        H = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1], device=DEV), (n, m)).coalesce()
        lin1, lin2 = torch.nn.Linear(d, 64).to(DEV), torch.nn.Linear(64, d).to(DEV)
        Dv = torch.sparse.sum(H, 1).to_dense().clamp(min=1); De = torch.sparse.sum(H, 0).to_dense()
        def layer(X): return torch.sparse.mm(H, torch.sparse.mm(H.t(), X) / De[:, None]) / Dv[:, None]
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            for _ in range(reps):
                lin2(layer(torch.relu(lin1(layer(G["Xo"])))))
        torch.cuda.synchronize()
        return (time.time() - t0) / reps

    def graph(n, m, k):
        rs = np.random.RandomState(0)
        E = torch.tensor(np.stack([rs.choice(n, k, replace=False) for _ in range(m)]), device=DEV)
        Xo = torch.randn(n, gen.D, device=DEV)
        return {"Xo": Xo, "Wo": torch.ones_like(Xo), "E": E, "n": n}
    base = dict(n=600, m=900, k=3, R=16, mode="gd")
    for label, cfg in [("base", {}), ("hyperedges_x10", dict(n=6000, m=9000)), ("size_k_x2", dict(k=6)),
                       ("rounds_x2", dict(R=32)), ("heavy_ball", dict(mode="hb"))]:
        c = {**base, **cfg}
        G = graph(c["n"], c["m"], c["k"])
        timed(G, 2); hgnn_time(G, 3)  # warm-up
        tt, mem = timed(G, c["R"], mode=c["mode"])
        calls = c["R"] * 4 * (c["m"] + c["n"])
        token_work = c["R"] * 4 * (c["m"] * c["k"] ** 2 + c["n"])
        out["cost"].append({"scale": label, **c, "denoiser_calls": calls, "attention_work_units": token_work,
                            "time_s": tt, "peak_mem_MB": mem, "hgnn_2layer_time_s": hgnn_time(G)})
        print(out["cost"][-1], flush=True)
    save_json(out, os.path.join(OUT, "m4.json"))
    return out


# ============================================================================
# M5: repeated information counted once
# ============================================================================
def m5():
    res = []
    for rho in [0.0, 0.5, 0.9, 1.0]:
        for s in SEEDS:
            model = load(f"m5_{rho}_s{s}")
            seed_all(500 + s)
            X = data_m5(rho, 4000)
            # clamped query on A (slot 0); Jacobian of x_hat_A,value wrt the values of B, B', C
            Xg = X.clone().requires_grad_(True)
            B, k, d = X.shape
            eps = torch.randn(B, d, device=DEV)
            tq = 1e-3
            z = torch.cat([(tq * Xg[:, :1] + (1 - tq) * eps[:, None]), Xg[:, 1:]], 1)
            t = torch.ones(B, k, device=DEV); t[:, 0] = tq
            xa = model.xhat(z, t)[:, 0, 0]
            J = torch.autograd.grad(xa.sum(), Xg)[0][:, 1:, 0].mean(0)  # mean d xhat_A / d value of B,B',C
            Jb = float(J[0].abs() + J[1].abs()); Jc = float(J[2].abs())
            share = Jb / (Jb + Jc)
            C = torch.tensor(m5_cov(rho), dtype=torch.float64)
            # ideal Gaussian coefficients (pseudo-inverse handles rho = 1)
            coef = C[0, 1:] @ torch.linalg.pinv(C[1:, 1:])
            ideal_formula = (2 * M5_R / (1 + rho)) / (2 * M5_R / (1 + rho) + M5_R)
            row = {"rho": rho, "seed": s, "J_B": float(J[0]), "J_Bp": float(J[1]), "J_C": float(J[2]),
                   "share_B_Bp_hyperjdr": share, "share_mean_agg": 2 / 3,
                   "share_ideal_formula": ideal_formula,
                   "ideal_coef": [float(c) for c in coef]}
            res.append(row); print(row, flush=True)
            del model
    save_json(res, os.path.join(OUT, "m5.json"))
    return res


# ============================================================================
# T1: low-pass / high-pass
# ============================================================================
def ring_graph_copies(n, copies):
    E = []
    for c in range(copies):
        E += [[c * n + v for v in e] for e in gen.ring(n)]
    return torch.tensor(E, device=DEV)


def t1(t=0.6, sigma=1.0):
    n, copies = 60, 50
    Lr = gen.ring_laplacian(n)
    mu, U = np.linalg.eigh(Lr)
    Ut = torch.tensor(U, dtype=torch.float32, device=DEV)
    E = ring_graph_copies(n, copies)
    v = ((1 - t) / t) ** 2
    res = []
    for rho in [0.2, 0.0, -0.3]:
        for s in SEEDS:
            model = load(f"ring_{rho}_s{s}")
            d = 4
            g_ = torch.Generator(device=DEV); g_.manual_seed(s)
            Xo = torch.randn(n * copies, d, device=DEV, generator=g_)
            rho_v, s_v = gen.smoothed(rho, 1.0, v)
            Qv = gen.gauss_Q(n, gen.ring(n), rho_v, s_v)
            Lmax = 1 / sigma ** 2 + np.linalg.eigvalsh(Qv)[-1]
            eta = 1.0 / Lmax
            Xh = rounds(model, Xo, torch.ones_like(Xo), sigma, E, t=t, R=400, eta=eta, S=8, seed=s)
            # per-mode gain: regress output coefficient on input coefficient (all copies, dims)
            ci = torch.einsum("vk,cvd->kcd", Ut, Xo.reshape(copies, n, d)).reshape(n, -1)
            co = torch.einsum("vk,cvd->kcd", Ut, Xh.reshape(copies, n, d)).reshape(n, -1)
            gain = ((ci * co).sum(1) / (ci * ci).sum(1)).cpu().numpy()
            # closed forms h(mu) = 1/(1+sigma^2(d_v + b mu)) at the smoothed and raw correlation
            def h_of(rh, ss):
                b = rh / (ss ** 2 * (1 - rh) * (1 + 2 * rh))
                dv = (1 / ss ** 2) * (1 - 3 * rh * 2 / (1 + 2 * rh))
                return 1 / (1 + sigma ** 2 * (dv + b * mu))
            h_s, h_r = h_of(rho_v, s_v), h_of(rho, 1.0)
            # coupling sign read from pulls on training-type hyperedges
            Ctr = torch.tensor(gen.sigma_k(3, rho), dtype=torch.float32, device=DEV)
            Lc = torch.linalg.cholesky(Ctr + 1e-6 * torch.eye(3, device=DEV))
            Xs = torch.einsum("ij,njd->nid", Lc, torch.randn(8000, 3, d, device=DEV))
            gm, _ = pulls(model, Xs, t, S=8)
            co_sum = Xs.sum(1, keepdim=True) - Xs
            slope = float((gm * co_sum).sum() / (co_sum * co_sum).sum())
            row = {"rho": rho, "seed": s, "t": t, "sigma": sigma, "rho_smoothed": rho_v,
                   "mae_vs_h_smoothed": float(np.abs(gain - h_s).mean()),
                   "mae_vs_h_raw": float(np.abs(gain - h_r).mean()),
                   "gain_low": float(gain[:5].mean()), "gain_high": float(gain[-5:].mean()),
                   "h_s_low": float(h_s[:5].mean()), "h_s_high": float(h_s[-5:].mean()),
                   "shape": ("low-pass" if gain[:5].mean() > gain[-5:].mean() + 0.02 else
                             "high-pass" if gain[-5:].mean() > gain[:5].mean() + 0.02 else "flat"),
                   "pull_slope": slope, "coupling_sign": int(np.sign(slope)) if abs(slope) > 1e-3 else 0,
                   "mu": mu.tolist(), "gain": gain.tolist(), "h_smoothed": h_s.tolist(), "h_raw": h_r.tolist()}
            res.append(row)
            print({k: v for k, v in row.items() if k not in ("mu", "gain", "h_smoothed", "h_raw")}, flush=True)
            del model
    save_json(res, os.path.join(OUT, f"t1{'' if t == 0.6 else '_t' + str(t)}.json"))
    return res


def t1b():
    return t1(t=0.8)


# ============================================================================
# T2: more rounds do not over-smooth
# ============================================================================
def dirichlet(X, E):
    tot = 0
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        tot = tot + ((X[E[:, a]] - X[E[:, b]]) ** 2).sum()
    return float(tot / X.shape[0])


def t2(t=0.6, sigma=1.0):
    out = {"gauss": [], "roles": []}
    Rs = [1, 2, 4, 8, 16, 32, 64]
    # (a) Gaussian ring, rho = 0.2: learned forces vs closed form; oracle forces with/without spring
    n, copies, d = 60, 20, 4
    E = ring_graph_copies(n, copies)
    v = ((1 - t) / t) ** 2
    rho_v, s_v = gen.smoothed(0.2, 1.0, v)
    Qv1 = gen.gauss_Q(n, gen.ring(n), rho_v, s_v)
    Qv = torch.tensor(np.kron(np.eye(copies), Qv1), dtype=torch.float32, device=DEV)
    eta = 1.0 / (1 / sigma ** 2 + np.linalg.eigvalsh(Qv1)[-1])
    for s in SEEDS:
        model = load(f"ring_0.2_s{s}")
        g_ = torch.Generator(device=DEV); g_.manual_seed(s)
        Xo = torch.randn(n * copies, d, device=DEV, generator=g_)
        Xstar = torch.linalg.solve(torch.eye(n * copies, device=DEV) + sigma ** 2 * Qv, Xo)
        for spring in [True, False]:
            rec = {}
            def record(r, X):
                if r + 1 in Rs:
                    rec[r + 1] = {"dist_closed_form": float((X - Xstar).norm() / Xstar.norm()) if spring else None,
                                  "dirichlet": dirichlet(X, E), "norm": float(X.norm() / Xo.norm())}
            rounds(model, Xo, torch.ones_like(Xo), sigma, E, t=t, R=64, eta=eta, S=8, seed=s, spring=spring, record=record)
            # oracle Gaussian forces, same step
            Xg = Xo.clone(); rec_o = {}
            for r in range(64):
                grad = Qv @ Xg + ((Xg - Xo) / sigma ** 2 if spring else 0)
                Xg = Xg - eta * grad
                if r + 1 in Rs:
                    rec_o[r + 1] = {"dist_closed_form": float((Xg - Xstar).norm() / Xstar.norm()) if spring else None,
                                    "dirichlet": dirichlet(Xg, E), "norm": float(Xg.norm() / Xo.norm())}
            out["gauss"].append({"seed": s, "spring": spring, "learned": rec, "oracle": rec_o})
        del model
    # (b) role hypergraph (medium separation): Dirichlet energy and distance between roles
    for s in SEEDS:
        model = load(f"mix_medium_s{s}")
        G = gen.make_hypergraph("medium", seed=200 + s)
        Ru, inv = unique_roles(G["R"])
        rid = inv[G["roles"]]
        g_ = torch.Generator(device=DEV); g_.manual_seed(7)
        pa = torch.randint(0, G["n"], (20000,), device=DEV, generator=g_); pb = torch.randint(0, G["n"], (20000,), device=DEV, generator=g_)
        diff = rid[pa] != rid[pb]
        def between(X): return float((X[pa[diff]] - X[pb[diff]]).norm(dim=-1).mean())
        for spring in [True, False]:
            rec = {}
            def record(r, X):
                if r + 1 in Rs:
                    rec[r + 1] = {"dirichlet": dirichlet(X, G["E"]), "between_roles": between(X)}
            rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=64, eta=0.02, S=4, seed=s, spring=spring, record=record)
            out["roles"].append({"seed": s, "spring": spring, "hyperjdr": rec})
        # contrast: repeated mean aggregation (explicit steps, HGNN without weights)
        H = incidence_dense(G["n"], G["E"]); Dv = H.sum(1).clamp(min=1); De = H.sum(0)
        Y = fill_masked(G, G["Xo"].sum(0) / G["Wo"].sum(0)); rec = {}
        for r in range(64):
            Y = (H @ ((H.T @ Y) / De[:, None])) / Dv[:, None]
            if r + 1 in Rs:
                rec[r + 1] = {"dirichlet": dirichlet(Y, G["E"]), "between_roles": between(Y)}
        out["roles"].append({"seed": s, "spring": None, "mean_aggregation": rec,
                             "complete": {"dirichlet": dirichlet(G["Xc"], G["E"]), "between_roles": between(G["Xc"])}})
        del model
    save_json(out, os.path.join(OUT, "t2.json"))
    return out


# ============================================================================
# T3: errors in the pulls stay bounded (oracle Gaussian forces + injected errors)
# ============================================================================
def t3():
    n = 200
    Q = torch.tensor(gen.gauss_Q(n, gen.ring(n), 0.2), dtype=torch.float64, device=DEV)
    evQ, UQ = torch.linalg.eigh(Q)
    res = []
    for sigma in [0.5, 1.0, 2.0]:
        H = torch.eye(n, dtype=torch.float64, device=DEV) / sigma ** 2 + Q
        m_, L_ = float(evQ[0]) + 1 / sigma ** 2, float(evQ[-1]) + 1 / sigma ** 2
        eta = 2 / (m_ + L_); rho_c = max(abs(1 - eta * m_), abs(1 - eta * L_))
        g_ = torch.Generator(device=DEV); g_.manual_seed(0)
        x = torch.randn(n, dtype=torch.float64, device=DEV, generator=g_)
        xs = torch.linalg.solve(H, x / sigma ** 2)
        for eps in [0.01, 0.1, 1.0]:
            for kind in ["random", "adversarial"]:
                X = x.clone(); Xc = x.clone(); rec = {}
                for r in range(1, 1001):
                    if kind == "random":
                        dl = torch.randn(n, dtype=torch.float64, device=DEV, generator=g_); dl = eps * dl / dl.norm()
                    else:
                        dl = eps * UQ[:, 0]  # constant along the softest mode of H
                    X = X - eta * (H @ X - x / sigma ** 2 + dl)
                    Xc = Xc - eta * (H @ Xc - x / sigma ** 2)
                    if r in (10, 100, 1000):
                        bound_r = float(eta * eps * (1 - rho_c ** r) / (1 - rho_c))
                        rec[r] = {"dist_to_balance": float((X - xs).norm()), "dev_from_errorfree_run": float((X - Xc).norm()),
                                  "bound_dev_r": bound_r}
                res.append({"sigma": sigma, "eps": eps, "kind": kind, "m": m_, "L": L_, "eps_over_m": eps / m_,
                            "rounds": rec})
                print(res[-1], flush=True)
    save_json(res, os.path.join(OUT, "t3.json"))
    return res


# ============================================================================
# T4: members that repel one another (oracle Gaussian, signed couplings)
# ============================================================================
def signed_Q(n, edges, sign_fn, rho, s=1.0):
    Q = np.eye(n) / s ** 2
    for e in edges:
        k = len(e)
        Dm = np.diag(sign_fn(e))
        Sig = Dm @ gen.sigma_k(k, rho, s) @ Dm
        Q[np.ix_(e, e)] += np.linalg.inv(Sig) - np.eye(k) / s ** 2
    return Q


def couplings(Q):
    W = -(Q - np.diag(np.diag(Q)))
    return W  # positive = attractive


def t4(sigma=1.0):
    rs = np.random.RandomState(0)
    res = {}
    n = 40
    camp = np.where(np.arange(n) < n // 2, 1, -1); rs.shuffle(camp)
    P = np.where(camp > 0)[0]; N_ = np.where(camp < 0)[0]
    bal_edges, fr_edges = [], []
    for _ in range(3):  # every node in 3 hyperedges
        p, q = rs.permutation(P), rs.permutation(N_)
        bal_edges += [[p[2 * i], p[2 * i + 1], q[2 * i], q[2 * i + 1]] for i in range(len(P) // 2)]
        a = rs.permutation(n)
        fr_edges += [list(a[3 * i:3 * i + 3]) for i in range(n // 3)]
    Qb = signed_Q(n, bal_edges, lambda e: camp[e], 0.2)
    Qf = signed_Q(n, fr_edges, lambda e: np.ones(len(e)), -0.2)
    for name, Q, edges in [("balanced", Qb, bal_edges), ("frustrated", Qf, fr_edges)]:
        r = {"Q_min_eig": float(np.linalg.eigvalsh(Q)[0])}
        H = np.eye(n) / sigma ** 2 + Q
        r["H_min_eig"] = float(np.linalg.eigvalsh(H)[0])
        # role recovery: x* = a * camp + individual variation; observations add noise
        accs_o, accs_f = [], []
        for trial in range(300):
            xstar = 1.0 * camp + 0.5 * rs.randn(n)
            xo = xstar + 1.5 * rs.randn(n)
            xf = np.linalg.solve(H, xo / sigma ** 2)
            acc = lambda z: max(np.mean(np.sign(z) == camp), np.mean(np.sign(z) == -camp))
            accs_o.append(acc(xo)); accs_f.append(acc(xf))
        r["camp_acc_observed"] = float(np.mean(accs_o)); r["camp_acc_filled"] = float(np.mean(accs_f))
        W = couplings(Q); nz = np.abs(W) > 1e-12
        r["frac_negative_couplings"] = float((W[nz] < 0).mean())
        Dm = np.diag(camp)
        Wf = couplings(Dm @ Q @ Dm)
        r["frac_negative_after_camp_flip"] = float((Wf[nz] < 0).mean())
        # best flip by exhaustive search on a 14-node induced subgraph
        sub = list(range(14)); Ws = W[np.ix_(sub, sub)]; nzs = np.abs(Ws) > 1e-12
        best = 1.0
        if nzs.any():
            for bits in range(2 ** 13):
                sg = np.array([1] + [1 if (bits >> i) & 1 else -1 for i in range(13)])
                F = Ws * np.outer(sg, sg)
                best = min(best, float((F[nzs] < 0).mean()))
        r["best_flip_frac_negative_14node_sub"] = best
        # frustrated cycles: triangles with negative sign product
        tri = 0; neg = 0
        for e in edges:
            for a, b, c in itertools.combinations(e, 3):
                tri += 1; neg += int(np.sign(W[a, b] * W[b, c] * W[a, c]) < 0)
        r["negative_triangles_frac"] = neg / max(tri, 1)
        # without the observation spring: signed consensus (Altafini) on the coupling Laplacian
        A = W.copy()
        Ls = np.diag(np.abs(A).sum(1)) - A
        r["signed_laplacian_min_eig"] = float(np.linalg.eigvalsh(Ls)[0])
        x = rs.randn(n); x0n = np.linalg.norm(x)
        dt = 0.5 / np.abs(np.linalg.eigvalsh(Ls)).max()
        for _ in range(20000):
            x = x - dt * Ls @ x
        r["no_spring_norm_ratio"] = float(np.linalg.norm(x) / x0n)
        r["no_spring_camp_pattern_corr"] = float(abs(np.corrcoef(x, camp)[0, 1])) if np.linalg.norm(x) > 1e-8 else 0.0
        res[name] = r
        print(name, r, flush=True)
    save_json(res, os.path.join(OUT, "t4.json"))
    return res


# ============================================================================
# A2: the noise level
# ============================================================================
def a2():
    mt, _, _ = gen.truth("medium")
    res = []
    for s in SEEDS:
        model = load(f"mix_medium_s{s}")
        G = gen.make_hypergraph("medium", seed=200 + s)
        X, E = G["Xc"], G["E"]
        post, Ru, _ = true_role_posterior(G, mt)
        for t in [0.3, 0.5, 0.7, 0.85, 0.95]:
            v = ((1 - t) / t) ** 2
            g_ = torch.Generator(device=DEV); g_.manual_seed(s)
            per = []; tr = []
            for _ in range(8):
                Z = t * X + (1 - t) * torch.randn(X.shape, device=DEV, generator=g_)
                Dj, Di = joint_and_ind(model, Z[E], t); Tj, Ti = mt.noisy_post_mean(Z[E], t)
                per.append(Dj - Di); tr.append(Tj - Ti)
            per = torch.stack(per); tr = torch.stack(tr)
            gl, gt = per.mean(0), tr.mean(0)
            row = {"seed": s, "t": t}
            row["cos_true_pull"] = cos_rows(gl, gt)[1]
            row["force_rel_err"] = float(((per - tr) ** 2).sum() / (tr ** 2).sum())  # per draw, in force units the 1/v cancels
            row["force_err_sq_feature_units"] = float(((per - tr) ** 2).sum(-1).mean() / v ** 2)
            row["force_drawvar_feature_units"] = float(per.var(0).sum(-1).mean() / v ** 2)
            Xh = rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, E, t=t, R=100, eta=0.02, S=4, seed=s)
            row["nmse_fixed_t"] = metrics(Xh, G, post, Ru)["nmse"] if torch.isfinite(Xh).all() else float("nan")
            res.append(row); print(row, flush=True)
        for a_, b_ in [(0.5, 0.9), (0.3, 0.7)]:
            sched = lambda r, R, a_=a_, b_=b_: a_ + (b_ - a_) * r / max(R - 1, 1)
            Xh = rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, E, R=100, eta=0.02, S=4, seed=s, t_sched=sched)
            res.append({"seed": s, "t": f"anneal {a_}->{b_}", "nmse_fixed_t": metrics(Xh, G, post, Ru)["nmse"]})
            print(res[-1], flush=True)
        del model
    save_json(res, os.path.join(OUT, "a2.json"))
    return res


# ============================================================================
# A3: how far information travels per round
# ============================================================================
def hop_dist(n, E, src):
    nb = [set() for _ in range(n)]
    for e in E.tolist():
        for a in e:
            nb[a].update(e)
    dist = [-1] * n; dist[src] = 0; fr = [src]
    while fr:
        nf = []
        for u in fr:
            for w in nb[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1; nf.append(w)
        fr = nf
    return torch.tensor(dist, device=DEV)


def a3(R=8):
    res = []
    for s in SEEDS:
        model = load(f"mix_medium_s{s}")
        G = gen.make_hypergraph("medium", seed=200 + s)
        rs = np.random.RandomState(s)
        srcs = rs.choice(G["n"], 10, replace=False)
        for src in srcs:
            hd = hop_dist(G["n"], G["E"], int(src))
            Xp = G["Xo"].clone(); Xp[src, 0] += 2.0
            ra, rb = [], []
            rounds(model, G["Xo"], G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=R, eta=0.02, S=4, seed=123, record=lambda r, X: ra.append(X.clone()))
            rounds(model, Xp, G["Wo"], gen.SIG_OBS, G["E"], t=0.7, R=R, eta=0.02, S=4, seed=123, record=lambda r, X: rb.append(X.clone()))
            for r in range(R):
                dlt = (rb[r] - ra[r]).norm(dim=-1)
                for h in [0, 1, 2, 3, 4]:
                    sel = hd == h
                    if sel.any():
                        res.append({"seed": s, "src": int(src), "round": r + 1, "hop": h, "resp": float(dlt[sel].mean())})
        del model
    # aggregate
    agg = {}
    for row in res:
        agg.setdefault((row["round"], row["hop"]), []).append(row["resp"])
    table = [{"round": r, "hop": h, "mean_resp": float(np.mean(v)), "max_resp": float(np.max(v))} for (r, h), v in sorted(agg.items())]
    out = {"table": table}
    save_json(out, os.path.join(OUT, "a3.json"))
    print(table, flush=True)
    return out


# ============================================================================
# A4: cycles (Bethe) vs hypertrees
# ============================================================================
def kl_gauss(S1, S0):
    k = S0.shape[0]
    return 0.5 * (np.trace(np.linalg.solve(S0, S1)) - k + np.linalg.slogdet(S0)[1] - np.linalg.slogdet(S1)[1])


def a4(t=0.8):
    out = {"exact": [], "learned": []}
    for rho in [0.1, 0.2]:
        Et, nt = gen.hypertree(100)
        for name, n, E in [("hypertree", nt, Et), ("ring", 200, gen.ring(200))]:
            Q = gen.gauss_Q(n, E, rho)
            ev = np.linalg.eigvalsh(Q)
            C = np.linalg.inv(Q)
            S0 = gen.sigma_k(3, rho)
            kls = [kl_gauss(C[np.ix_(e, e)], S0) for e in E]
            out["exact"].append({"rho": rho, "graph": name, "Q_min_eig": float(ev[0]), "mean_KL_edge_marginal": float(np.mean(kls)),
                                 "mean_offdiag_corr_model": float(np.mean([C[e[0], e[1]] / math.sqrt(C[e[0], e[0]] * C[e[1], e[1]]) for e in E])),
                                 "rho_target": rho})
            print(out["exact"][-1], flush=True)
    # learned: Langevin sampling of the prior (no observation spring), rho = 0.2 denoiser
    v = ((1 - t) / t) ** 2
    rho_v, s_v = gen.smoothed(0.2, 1.0, v)
    S0 = gen.sigma_k(3, rho_v, s_v)
    Et, nt = gen.hypertree(100)
    for s in SEEDS:
        model = load(f"ring_0.2_s{s}")
        for name, n, E in [("hypertree", nt, Et), ("ring", 200, gen.ring(200))]:
            Et_ = torch.tensor(E, device=DEV)
            chains = 50
            Eb = torch.cat([Et_ + c * n for c in range(chains)])
            X0 = torch.randn(n * chains, 4, device=DEV) * s_v
            Xm, Xs = rounds(model, X0, torch.zeros_like(X0), 1.0, Eb, t=t, R=2000, eta=0.01, S=1, spring=False,
                            mode="langevin", langevin_burn=1000, thin=20, seed=s)
            Xs = Xs.reshape(Xs.shape[0], chains, n, 4)
            kls = []
            for e in E[:: max(1, len(E) // 40)]:
                Y = Xs[:, :, e, :].permute(0, 1, 3, 2).reshape(-1, 3).double().cpu().numpy()
                kls.append(kl_gauss(np.cov(Y.T), S0))
            # exact Bethe target for the smoothed model
            Qv = gen.gauss_Q(n, E, rho_v, s_v); Cv = np.linalg.inv(Qv)
            kl_exact = float(np.mean([kl_gauss(Cv[np.ix_(e, e)], S0) for e in E[:: max(1, len(E) // 40)]]))
            out["learned"].append({"seed": s, "graph": name, "mean_KL_sampled_edge_marginal": float(np.mean(kls)),
                                   "exact_KL_same_model": kl_exact})
            print(out["learned"][-1], flush=True)
        del model
    save_json(out, os.path.join(OUT, "a4.json"))
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        t0 = time.time()
        globals()[name]()
        print(f"== {name} done in {time.time()-t0:.0f}s", flush=True)
