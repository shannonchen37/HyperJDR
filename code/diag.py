"""Diagnostics for M4 (learned-force convergence) and T2 (no collapse without spring)."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import gen
import exp_ch4 as E4
from exp_ch4 import learned_forces, load
out = {}
# ---- M4: plain vs heavy ball with learned forces, long budget, frozen noise
model = load("mix_low_s0"); G = gen.make_hypergraph("low", seed=200)
def run_det(eta, beta, R):
    X = G["Xo"].clone(); Xp = X.clone(); traj = []
    for r in range(R):
        pr, hy = learned_forces(model, X, G["E"], 0.7, S=1, gen_=torch.Generator(device=DEV).manual_seed(0))
        grad = -pr - hy + G["Wo"] / gen.SIG_OBS ** 2 * (X - G["Xo"])
        Xn = X - eta * grad + beta * (X - Xp); Xp, X = X, Xn
        traj.append(X.clone())
    return traj
ref = run_det(0.02, 0.8, 3000)[-1]          # heavy-ball endpoint as reference
e0 = (G["Xo"] - ref).norm()
res = {}
for name, beta, R in [("gd", 0.0, 8000), ("hb", 0.8, 1500)]:
    tr = run_det(0.02, beta, R)
    errs = [float((x - ref).norm() / e0) for x in tr]
    res[name] = {"rounds_to_1e-3": next((i + 1 for i, e in enumerate(errs) if e < 1e-3), None),
                 "err_at": {str(k): errs[k - 1] for k in [100, 500, 1500, 3000, 8000] if k <= R}}
    # empirical contraction rate over the last half
    a, b = errs[len(errs) // 4], errs[len(errs) // 2]
    res[name]["rate_per_round"] = (b / a) ** (1 / (len(errs) // 2 - len(errs) // 4)) if a > 0 else None
out["m4_learned"] = res; print(res, flush=True)
del model
# ---- T2: learned vs exact forces on the Gaussian ring (rho = 0.2), no spring
t, sigma = 0.6, 1.0
n, copies, d = 60, 20, 4
Eg = E4.ring_graph_copies(n, copies)
v = ((1 - t) / t) ** 2
rho_v, s_v = gen.smoothed(0.2, 1.0, v)
Qv = torch.tensor(np.kron(np.eye(copies), gen.gauss_Q(n, gen.ring(n), rho_v, s_v)), dtype=torch.float32, device=DEV)
model = load("ring_0.2_s0")
g_ = torch.Generator(device=DEV); g_.manual_seed(0)
Xo = torch.randn(n * copies, d, device=DEV, generator=g_)
def forces(X, S=32):
    pr, hy = learned_forces(model, X, Eg, t, S=S, gen_=torch.Generator(device=DEV).manual_seed(1))
    return pr + hy, pr, hy
def rel(a, b): return float((a - b).norm() / b.norm().clamp(min=1e-12))
eta = 1.0 / (1 / sigma ** 2 + float(torch.linalg.eigvalsh(Qv[:n, :n].double())[-1]))
X = Xo.clone(); diag = []
for r in range(64):
    F, pr, hy = forces(X, S=8)
    if r in (0, 3, 15, 63):
        Fo = -(Qv @ X)
        diag.append({"round": r + 1, "norm_X_rel": float(X.norm() / Xo.norm()), "rel_err_total_force": rel(F, Fo),
                     "cos_total_force": float((F * Fo).sum() / (F.norm() * Fo.norm())),
                     "learned_force_norm_rel_to_exact": float(F.norm() / Fo.norm())})
    X = X + eta * F
out["t2_traj"] = diag; print(diag, flush=True)
# force at the point the learned rounds settle on, and at zero / at a common value
Fend, pr_end, hy_end = forces(X, S=64)
out["t2_end"] = {"norm_X_rel": float(X.norm() / Xo.norm()), "learned_force_rel_to_X": float(Fend.norm() / X.norm()),
                 "exact_force_rel_to_X": float((Qv @ X).norm() / X.norm()),
                 "prior_force_rel": float(pr_end.norm() / X.norm()), "hyper_force_rel": float(hy_end.norm() / X.norm())}
Z0 = torch.zeros_like(Xo); Fz, _, _ = forces(Z0, S=64)
out["t2_force_at_zero_per_node"] = float(Fz.norm() / (Fz.shape[0] ** 0.5))
C = Xo.mean(0, keepdim=True).expand_as(Xo).contiguous(); Fc, prc, hyc = forces(C, S=64)
out["t2_consensus"] = {"hyper_force_rel": float(hyc.norm() / C.norm()), "prior_force_rel": float(prc.norm() / C.norm()),
                       "exact_hyper_force_rel": 0.0}
print(out["t2_end"], out["t2_force_at_zero_per_node"], out["t2_consensus"], flush=True)
save_json(out, os.path.join(ROOT, "results", "ch4", "diag_m4_t2.json"))
print("DIAG_DONE", flush=True)
