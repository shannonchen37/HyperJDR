"""M4 follow-up: convergence rate over a wide range of kappa (oracle Gaussian forces on the ring).
rho near 1/4 makes lambda_min(Q) small, so kappa grows as the observation spring weakens."""
import os, sys, json, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, DEV, save_json
import gen
from exp_ch4 import rounds_to_tol, heavy_ball_params
n = 200
rows = []
for rho in [0.2, 0.24, 0.249]:
    Q = torch.tensor(gen.gauss_Q(n, gen.ring(n), rho), dtype=torch.float64, device=DEV)
    ev = torch.linalg.eigvalsh(Q)
    for sigma in [0.3, 1, 3, 10, 30, 100]:
        H = torch.eye(n, dtype=torch.float64, device=DEV) / sigma ** 2 + Q
        m_, L_ = float(ev[0] + 1 / sigma ** 2), float(ev[-1] + 1 / sigma ** 2)
        x = torch.randn(n, dtype=torch.float64, device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))
        b = x / sigma ** 2
        eta, beta = heavy_ball_params(m_, L_)
        rows.append({"rho": rho, "sigma": sigma, "kappa": L_ / m_, "rounds_gd": rounds_to_tol(H, b, x, 2 / (m_ + L_)),
                     "rounds_hb": rounds_to_tol(H, b, x, eta, beta)})
        print(rows[-1], flush=True)
K = np.log([r["kappa"] for r in rows if r["kappa"] > 5])
sl = lambda k: float(np.polyfit(K, np.log([r[k] for r in rows if r["kappa"] > 5]), 1)[0])
out = {"rows": rows, "slope_gd_kappa_gt5": sl("rounds_gd"), "slope_hb_kappa_gt5": sl("rounds_hb")}
print(out["slope_gd_kappa_gt5"], out["slope_hb_kappa_gt5"])
save_json(out, os.path.join(ROOT, "results", "ch4", "m4_kappa.json"))
