"""Generated hypergraphs for Appendix E of the proposal (M1-M6, T1-T4, A1-A4)."""
import math, itertools
import numpy as np
import torch
from common import DEV, MixtureTruth

D = 16          # feature dimension
S_IND = 0.5     # individual variation of a node around its role mean
SIG_OBS = 0.5   # observation noise (the observation spring uses this sigma)
SEPS = {"none": 0.0, "low": 1.0, "medium": 2.5, "high": 5.0}


def roles_and_types(delta):
    """Base roles a,b,c live in dims 0-7; group types differ by delta along
    directions w1..w3 in dims 8-15 (the dims that are masked for half the nodes).
    T0=(a,b,c) T1=(a,b,c') T2=(a,b',c) T3=(a',b,c), x' = x + delta*w."""
    g = np.random.RandomState(11)
    base = g.randn(3, 8) * 1.2
    base -= base.mean(0)
    a, b, c = [np.concatenate([v, np.zeros(8)]) for v in base]
    W = g.randn(3, 8); W /= np.linalg.norm(W, axis=1, keepdims=True)
    w = [np.concatenate([np.zeros(8), v]) for v in W]
    R = np.stack([a, b, c, c + delta * w[0], b + delta * w[1], a + delta * w[2]])  # roles 0..5
    type_roles = [[0, 1, 2], [0, 1, 3], [0, 4, 2], [5, 1, 2]]
    return R, type_roles


def truth(setting):
    """MixtureTruth of p_3 for a setting in SEPS or 'indep'."""
    if setting == "indep":
        R, tr = roles_and_types(SEPS["medium"])
        freq = np.zeros(len(R))
        for T in tr:
            for r in T:
                freq[r] += 1
        freq /= freq.sum()
        types, w = [], []
        for trip in itertools.combinations_with_replacement(range(len(R)), 3):
            # probability of the multiset under iid role draws
            cnt = np.bincount(trip, minlength=len(R))
            mult = math.factorial(3) / np.prod([math.factorial(c) for c in cnt])
            types.append(np.stack([R[i] for i in trip])); w.append(mult * np.prod([freq[i] for i in trip]))
        return MixtureTruth(types, list(np.array(w) / sum(w)), S_IND), R, None
    R, tr = roles_and_types(SEPS[setting])
    types = [np.stack([R[i] for i in T]) for T in tr]
    return MixtureTruth(types, [0.25] * 4, S_IND), R, tr


def role_freq(tr, nroles=6):
    f = np.zeros(nroles)
    for T in tr:
        for r in T:
            f[r] += 1
    return f / f.sum()


def make_hypergraph(setting, n=600, m=900, seed=0, mask_frac=0.5):
    """Cyclic generated hypergraph. Returns dict with E (m,3), roles (n,),
    Xc complete (n,D), Xo observed (n,D, masked dims = 0), Wo (n,D) 1 observed/0 masked."""
    rs = np.random.RandomState(seed)
    if setting == "indep":
        R, tr = roles_and_types(SEPS["medium"])
    else:
        R, tr = roles_and_types(SEPS[setting])
    f = role_freq(tr)
    counts = np.round(f * n).astype(int); counts[0] += n - counts.sum()
    roles = np.concatenate([[r] * c for r, c in enumerate(counts)]); rs.shuffle(roles)
    by_role = [np.where(roles == r)[0] for r in range(len(R))]
    E = []
    for _ in range(m):
        if setting == "indep":
            E.append(rs.choice(n, 3, replace=False))
        else:
            T = tr[rs.randint(4)]
            E.append([rs.choice(by_role[r]) for r in T])
            if len(set(E[-1])) < 3:  # resample duplicates
                E.pop(); continue
    E = np.array(E)
    Xc = R[roles] + S_IND * rs.randn(n, D)
    Xo = Xc + SIG_OBS * rs.randn(n, D)
    Wo = np.ones((n, D))
    masked = rs.rand(n) < mask_frac
    Wo[masked, 8:] = 0
    Xo = Xo * Wo
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=DEV)
    return {"E": T(E, torch.long), "roles": T(roles, torch.long), "Xc": T(Xc), "Xo": T(Xo), "Wo": T(Wo),
            "masked": T(masked, torch.bool), "R": T(R), "n": n, "setting": setting}


# ---------------------------------------------------------------- Gaussian
def sigma_k(k, rho, s=1.0):
    return s ** 2 * ((1 - rho) * np.eye(k) + rho * np.ones((k, k)))


def gauss_Q(n, E, rho, s=1.0):
    """Proposition 1: Q of the product model with exchangeable Gaussian factors.
    E: list of hyperedges (index lists). Built directly from the factors."""
    Q = np.eye(n) / s ** 2
    for e in E:
        k = len(e)
        P = np.linalg.inv(sigma_k(k, rho, s)) - np.eye(k) / s ** 2
        Q[np.ix_(e, e)] += P
    return Q


def smoothed(rho, s, v):
    """Exchangeable Gaussian convolved with N(0, v I): (rho', s')."""
    s2 = s ** 2 + v
    return rho * s ** 2 / s2, math.sqrt(s2)


def ring(n):
    return [[v, (v + 1) % n, (v + 2) % n] for v in range(n)]


def hypertree(m, seed=0):
    rs = np.random.RandomState(seed)
    E = [[0, 1, 2]]; nn_ = 3
    for _ in range(m - 1):
        a = rs.randint(nn_)
        E.append([a, nn_, nn_ + 1]); nn_ += 2
    return E, nn_


def ring_laplacian(n):
    L = np.zeros((n, n))
    for e in ring(n):
        L[np.ix_(e, e)] += 3 * np.eye(3) - np.ones((3, 3))
    return L
