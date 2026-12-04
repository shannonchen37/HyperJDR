"""Shared pieces for the HyperJDR synthetic verification experiments.

Denoiser: a set Transformer (no position embeddings, per-token noise level),
trained either with clean prediction + velocity loss (JiT) or with noise
prediction (DDPM baseline). Noise path z_t = t x + (1 - t) eps, t=1 clean.
"""
import math, json, os, time, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Repository root: code/ holds the scripts, results/ the outputs, ckpt/ and logs/ are created on demand.
ROOT = os.environ.get("JDR_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


# ----------------------------------------------------------------------------
# Denoiser
# ----------------------------------------------------------------------------
class TimeEmb(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h
        self.mlp = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))

    def forward(self, t):  # t (...,)
        half = self.h // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = (t[..., None] * 1000.0) * freqs
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))


class SetDenoiser(nn.Module):
    """Permutation-equivariant denoiser D(Z, t) over the members of a hyperedge.

    z: (B, k, d); t: (B, k) per-token noise level (1 = clean / clamped);
    mask: (B, k) bool, True for real members. Output (B, k, d): x-hat for
    pred='x' (JiT) or eps-hat for pred='eps' (DDPM).
    """

    def __init__(self, d, h=256, layers=4, heads=4, pred="x"):
        super().__init__()
        self.d, self.pred = d, pred
        self.inp = nn.Linear(d, h)
        self.temb = TimeEmb(h)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(h, heads, 4 * h, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(h)
        self.out = nn.Linear(h, d)

    def forward(self, z, t, mask=None, return_hidden=False):
        hdn = self.inp(z) + self.temb(t)
        kpm = None if mask is None else ~mask
        for b in self.blocks:
            hdn = b(hdn, src_key_padding_mask=kpm)
        hdn = self.norm(hdn)
        o = self.out(hdn)
        return (o, hdn) if return_hidden else o

    def xhat(self, z, t, mask=None):
        """Clean prediction regardless of parameterization."""
        o = self.forward(z, t, mask)
        if self.pred == "x":
            return o
        tt = t[..., None].clamp(min=1e-3)
        return (z - (1 - t[..., None]) * o) / tt


def sample_t(shape, device, pm=-0.8, ps=0.8):
    """JiT logit-normal noise level, t=sigmoid(n), n~N(pm, ps^2)."""
    return torch.sigmoid(torch.randn(shape, device=device) * ps + pm).clamp(1e-3, 1 - 1e-3)


def train_denoiser(X, pred="x", steps=20000, bs=512, lr=3e-4, h=256, layers=4,
                   p_single=0.2, p_clamp=0.5, node_by_node=False, p_pair=0.0, seed=0, log_every=2000,
                   logf=None):
    """X: (N, k, d) training hyperedge configurations (float tensor, on CPU or GPU).

    Batch items are of three kinds: whole hyperedge at one shared noise level;
    whole hyperedge with a random subset of members clamped clean (t=1, no loss),
    the separate-noise-level scheme that makes the clamped conditional query exact;
    one-member configurations drawn by incidence (own estimate / marginal).
    p_pair > 0 adds two-member configurations (pair marginals, for O-information).
    node_by_node=True trains on one-member configurations only (JiT node by node).
    """
    seed_all(seed)
    X = X.to(DEV)
    N, k, d = X.shape
    model = SetDenoiser(d, h, layers, pred=pred).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    t0 = time.time()
    hist = []
    for step in range(steps):
        idx = torch.randint(0, N, (bs,), device=DEV)
        x = X[idx]
        if k > 1:  # random member order (data are exchangeable sets)
            perm = torch.argsort(torch.rand(bs, k, device=DEV), 1)
            x = torch.gather(x, 1, perm[..., None].expand(-1, -1, d))
        mask = torch.ones(bs, k, dtype=torch.bool, device=DEV)
        lossm = torch.ones(bs, k, device=DEV)
        t = sample_t((bs, 1), DEV).expand(bs, k).clone()
        if node_by_node:
            single = torch.ones(bs, dtype=torch.bool, device=DEV)
        else:
            single = torch.rand(bs, device=DEV) < p_single
        pair = (~single) & (torch.rand(bs, device=DEV) < p_pair) if (k > 2 and p_pair > 0) else torch.zeros(bs, dtype=torch.bool, device=DEV)
        if k > 1:
            # one-member items: keep slot 0 only
            mask[single, 1:] = False
            lossm[single, 1:] = 0
            # two-member items: keep slots 0 and 1 only
            mask[pair, 2:] = False
            lossm[pair, 2:] = 0
            clamp_items = (~single) & (~pair) & (torch.rand(bs, device=DEV) < p_clamp)
            # number clamped in 1..k-1, chosen among slots
            nc = torch.randint(1, k, (bs,), device=DEV)
            r = torch.rand(bs, k, device=DEV).argsort(1).argsort(1)  # random ranks
            cl = (r < nc[:, None]) & clamp_items[:, None]
            t[cl] = 1.0
            lossm[cl] = 0
        eps = torch.randn_like(x)
        z = t[..., None] * x + (1 - t[..., None]) * eps
        o = model(z, t, mask)
        if pred == "x":
            w = 1.0 / (1 - t).clamp(min=0.05) ** 2
            per = ((o - x) ** 2).mean(-1) * w
        else:
            per = ((o - eps) ** 2).mean(-1)
        loss = (per * lossm).sum() / lossm.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % log_every == 0:
            hist.append((step + 1, float(loss)))
            if logf:
                print(f"step {step+1} loss {float(loss):.4f} {time.time()-t0:.0f}s", file=logf, flush=True)
    model.eval()
    return model, {"train_time_s": time.time() - t0, "loss_hist": hist}


# ----------------------------------------------------------------------------
# Read-outs
# ----------------------------------------------------------------------------
@torch.no_grad()
def cond_mean_query(model, X, hide=0, t_q=1e-3, node_by_node=False, gen=None, n_draws=8):
    """Clamped conditional query: member `hide` at noise level t_q (~pure noise),
    the others clean (t=1). Returns x-hat of the hidden member, (B, d), averaged over
    n_draws noise draws of the hidden member (the ideal output does not depend on them)."""
    B, k, d = X.shape
    acc = torch.zeros(B, d, device=X.device)
    for _ in range(n_draws):
        eps = torch.randn(B, d, device=X.device, generator=gen)
        zA = t_q * X[:, hide] + (1 - t_q) * eps
        if node_by_node:
            acc += model.xhat(zA[:, None], torch.full((B, 1), t_q, device=X.device))[:, 0]
            continue
        z = X.clone(); z[:, hide] = zA
        t = torch.ones(B, k, device=X.device); t[:, hide] = t_q
        acc += model.xhat(z, t)[:, hide]
    return acc / n_draws


@torch.no_grad()
def cond_samples(model, X, hide=0, n=16, steps=50, t0=0.02, node_by_node=False):
    """Samples of p(x_hide | others) by Euler integration of dz/dt = v on the hidden
    member only, others clamped clean. Returns (n, B, d)."""
    B, k, d = X.shape
    out = []
    ts = torch.linspace(t0, 1.0, steps + 1, device=X.device)
    for _ in range(n):
        zA = torch.randn(B, d, device=X.device) * (1 - t0)
        for i in range(steps):
            t, tn = float(ts[i]), float(ts[i + 1])
            if node_by_node:
                xh = model.xhat(zA[:, None], torch.full((B, 1), t, device=X.device))[:, 0]
            else:
                z = X.clone(); z[:, hide] = zA
                tt = torch.ones(B, k, device=X.device); tt[:, hide] = t
                xh = model.xhat(z, tt)[:, hide]
            v = (xh - zA) / (1 - t)
            zA = zA + (tn - t) * v
        out.append(zA)
    return torch.stack(out)


@torch.no_grad()
def joint_and_ind(model, Z, t):
    """Z: (B,k,d) noisy hyperedges all at level t. Returns D_joint, D_ind (B,k,d)."""
    B, k, d = Z.shape
    tj = torch.full((B, k), t, device=Z.device)
    Dj = model.xhat(Z, tj)
    Di = model.xhat(Z.reshape(B * k, 1, d), torch.full((B * k, 1), t, device=Z.device)).reshape(B, k, d)
    return Dj, Di


@torch.no_grad()
def pulls(model, X, t, S=8, gen=None):
    """Pull g_{e,i} = E[x_i|Z_e,t] - E[x_i|z_i,t] averaged over S matched noise draws.
    X: (B,k,d) hyperedges. Returns mean pull (B,k,d) and per-draw pulls (S,B,k,d)."""
    gs = []
    for _ in range(S):
        eps = torch.randn(X.shape, device=X.device, generator=gen)
        Z = t * X + (1 - t) * eps
        Dj, Di = joint_and_ind(model, Z, t)
        gs.append(Dj - Di)
    gs = torch.stack(gs)
    return gs.mean(0), gs


@torch.no_grad()
def diag_cov(model, Z, t, joint=True, probes=8, h=1e-3):
    """Diagonal of Cov[x_i | Z] = (1-t)^2/t * dD_i/dz_i (second-order Tweedie),
    Hutchinson probes with central finite differences."""
    B, k, d = Z.shape
    acc = torch.zeros_like(Z)
    for _ in range(probes):
        v = torch.randint(0, 2, Z.shape, device=Z.device).float() * 2 - 1
        if joint:
            tj = torch.full((B, k), t, device=Z.device)
            jp = (model.xhat(Z + h * v, tj) - model.xhat(Z - h * v, tj)) / (2 * h)
        else:
            Zs, vs = Z.reshape(B * k, 1, d), v.reshape(B * k, 1, d)
            ts = torch.full((B * k, 1), t, device=Z.device)
            jp = ((model.xhat(Zs + h * vs, ts) - model.xhat(Zs - h * vs, ts)) / (2 * h)).reshape(B, k, d)
        acc += v * jp
    return (1 - t) ** 2 / t * acc / probes


def log_density(model, X, steps=200, probes=0, t_end=0.9):
    """log p_{t_end}(z) at z = t_end * X from the probability-flow ODE, integrated
    backward from t_end to 0. The read-out is the density of the slightly smoothed
    data (noise std (1-t_end)/t_end in feature units); stopping before t=1 avoids the
    1/(1-t) amplification of velocity errors. probes=0 uses the exact divergence."""
    B, k, d = X.shape
    D = k * d
    u = torch.linspace(0, 1, steps + 1, device=X.device)
    ts = (t_end * u).flip(0)  # t_end -> 0
    z = t_end * X.clone()
    div_int = torch.zeros(B, device=X.device)
    for i in range(steps):
        t, tn = float(ts[i]), float(ts[i + 1])
        zz = z.detach().requires_grad_(True)
        tt = torch.full((B, k), t, device=X.device)
        with torch.enable_grad():
            v = (model.xhat(zz, tt) - zz) / (1 - t)
            div = torch.zeros(B, device=X.device)
            if probes == 0:
                vf = v.reshape(B, D)
                for a in range(D):
                    g = torch.autograd.grad(vf[:, a].sum(), zz, retain_graph=a < D - 1)[0].reshape(B, D)
                    div += g[:, a]
            else:
                for p in range(probes):
                    e = torch.randint(0, 2, z.shape, device=X.device).float() * 2 - 1
                    g = torch.autograd.grad((v * e).sum(), zz, retain_graph=p < probes - 1)[0]
                    div += (g * e).sum((1, 2)) / probes
        dt = tn - t  # negative
        div_int += -div.detach() * dt
        z = z + dt * v.detach()
    logp0 = -0.5 * (z ** 2).sum((1, 2)) - 0.5 * D * math.log(2 * math.pi)
    return (logp0 - div_int).detach()


# ----------------------------------------------------------------------------
# Exact Gaussian-mixture hyperedge model (ground truth for generated data)
# ----------------------------------------------------------------------------
class MixtureTruth:
    """p_k(X) = sum_c w_c prod_j N(x_j; M[c,j], s^2 I). Components already include
    all member permutations, so the model is exchangeable."""

    def __init__(self, types, type_w, s):
        comps, ws = [], []
        for T, w in zip(types, type_w):
            perms = list(itertools.permutations(range(len(T))))
            for p in perms:
                comps.append(np.stack([T[i] for i in p]))
                ws.append(w / len(perms))
        self.M = torch.tensor(np.stack(comps), dtype=torch.float32, device=DEV)  # (C,k,d)
        self.logw = torch.log(torch.tensor(ws, dtype=torch.float32, device=DEV))
        self.s = s
        self.k, self.d = self.M.shape[1], self.M.shape[2]
        # single-member marginal: slot 0 of every component
        self.M1 = self.M[:, 0]

    def sample(self, N, gen=None):
        c = torch.multinomial(self.logw.exp(), N, replacement=True)
        return self.M[c] + self.s * torch.randn(N, self.k, self.d, device=DEV), c

    def _lognorm(self, x, mu, var):
        return -0.5 * ((x - mu) ** 2).sum(-1) / var - 0.5 * x.shape[-1] * math.log(2 * math.pi * var)

    def cond_post(self, XO):
        """XO: (B,k-1,d) co-members (clean). Returns component posterior (B,C) for
        member 0 = slot 0 and others = slots 1..k-1."""
        ll = self._lognorm(XO[:, None], self.M[None, :, 1:], self.s ** 2).sum(-1) + self.logw
        return torch.softmax(ll, -1)

    def cond_mean(self, XO):
        return self.cond_post(XO) @ self.M1

    def noisy_post_mean(self, Z, t):
        """E[x_i | Z (all members at level t)] for all i, and E[x_i | z_i]. Z (B,k,d)."""
        var = t ** 2 * self.s ** 2 + (1 - t) ** 2
        gain = t * self.s ** 2 / var
        ll = self._lognorm(Z[:, None], t * self.M[None], var).sum(-1) + self.logw  # (B,C)
        w = torch.softmax(ll, -1)
        cm = self.M[None] + gain * (Z[:, None] - t * self.M[None])  # (B,C,k,d)
        Dj = (w[..., None, None] * cm).sum(1)
        # individual: marginal of one member = mixture over components' slot 0
        ll1 = self._lognorm(Z[:, :, None], t * self.M1[None, None], var) + self.logw  # (B,k,C)
        w1 = torch.softmax(ll1, -1)
        cm1 = self.M1[None, None] + gain * (Z[:, :, None] - t * self.M1[None, None])
        Di = (w1[..., None] * cm1).sum(2)
        return Dj, Di

    def noisy_post_var(self, Z, t):
        """Diagonal Var[x_i | Z] (joint) and Var[x_i | z_i] (individual), Z (B,k,d)."""
        var = t ** 2 * self.s ** 2 + (1 - t) ** 2
        gain = t * self.s ** 2 / var
        cvar = self.s ** 2 * (1 - t * gain)
        ll = self._lognorm(Z[:, None], t * self.M[None], var).sum(-1) + self.logw
        w = torch.softmax(ll, -1)[..., None, None]
        cm = self.M[None] + gain * (Z[:, None] - t * self.M[None])
        mj = (w * cm).sum(1)
        Vj = cvar + (w * cm ** 2).sum(1) - mj ** 2
        ll1 = self._lognorm(Z[:, :, None], t * self.M1[None, None], var) + self.logw
        w1 = torch.softmax(ll1, -1)[..., None]
        cm1 = self.M1[None, None] + gain * (Z[:, :, None] - t * self.M1[None, None])
        mi = (w1 * cm1).sum(2)
        Vi = cvar + (w1 * cm1 ** 2).sum(2) - mi ** 2
        return Vj, Vi

    def smoothed(self, t):
        """The same mixture in feature units after adding noise of std (1-t)/t."""
        o = MixtureTruth.__new__(MixtureTruth)
        o.M, o.logw, o.k, o.d, o.M1 = self.M, self.logw, self.k, self.d, self.M1
        o.s = math.sqrt(self.s ** 2 + ((1 - t) / t) ** 2)
        return o

    def log_marg(self, X, slots):
        """log density of members X (B,m,d) as the slots `slots` (list) of p_k."""
        ll = self._lognorm(X[:, None], self.M[None][:, :, slots], self.s ** 2).sum(-1) + self.logw
        return torch.logsumexp(ll, -1)


def gaussian_fit(X, shrink=0.05):
    """Exchangeable Gaussian fit of hyperedge configurations X (N,k,d), with
    permutation augmentation and shrinkage. Returns mean (k*d,), cov (k*d,k*d)."""
    N, k, d = X.shape
    perms = list(itertools.permutations(range(k)))
    if len(perms) > 24:
        perms = perms[:24]
    Xa = torch.cat([X[:, list(p)] for p in perms]).reshape(-1, k * d).double()
    mu = Xa.mean(0)
    C = torch.cov(Xa.T)
    C = (1 - shrink) * C + shrink * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    return mu, C


def gauss_cond_mean(mu, C, XO, k, d, hide=0):
    """Linear conditional E[x_hide | X_O] of the Gaussian fit; XO (B,k-1,d) in slot order."""
    idxA = list(range(hide * d, (hide + 1) * d))
    idxO = [i for i in range(k * d) if i not in idxA]
    CAO = C[idxA][:, idxO]; COO = C[idxO][:, idxO]
    W = torch.linalg.solve(COO, CAO.T).T  # (d, (k-1)d)
    xo = XO.reshape(XO.shape[0], -1).double() - mu[idxO]
    return (mu[idxA] + xo @ W.T).float()
