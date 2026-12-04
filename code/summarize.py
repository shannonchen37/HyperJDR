"""Aggregate result JSONs into compact CSV tables and plots.

usage: python summarize.py <results_dir>   (e.g. experiments/results)
Writes <results_dir>/tables/*.csv and <results_dir>/plots/*.png, and prints
markdown tables used in SUMMARY.md.
"""
import sys, os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow
RD = sys.argv[1] if len(sys.argv) > 1 else "experiments/results"
TB = os.path.join(RD, "tables"); PL = os.path.join(RD, "plots")
os.makedirs(TB, exist_ok=True); os.makedirs(PL, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x):.3f}" if len(x) > 1 else f"{x[0]:.3f}"


def md(df):
    return df.to_markdown(index=False)


def load_dir(p):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(p, "*.json")))]


def j(name):
    p = os.path.join(RD, "ch4", name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


out = []
# ---------------------------------------------------------------- 3.5
r35 = load_dir(os.path.join(RD, "ch3", "35"))
if r35:
    df = pd.DataFrame(r35); df.to_csv(os.path.join(TB, "ch3_35_raw.csv"), index=False)
    rows = []
    for model in ["whole", "node"]:
        for d in [8, 512]:
            row = {"Model": f"JiT {'on whole hyperedges' if model=='whole' else 'node by node'}", "d": d}
            for kind, lab in [("indep", "(a) Independent"), ("gauss", "(b) Gaussian ρ=0.6"), ("mix", "(c) Mixture")]:
                sub = df[(df.kind == kind) & (df.d == d)]
                row[lab + " err"] = ms(sub[f"{model}_err"]) if len(sub) else "—"
            sub = df[(df.kind == "mix") & (df.d == d)]
            if len(sub):
                row["(c) modes: TV"] = ms(sub[f"{model}_mix_tv"])
                row["(c) both modes found"] = ms(sub[f"{model}_mix_bothmodes"])
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(TB, "ch3_35.csv"), index=False)
    ref = df.groupby(["kind", "d"]).R2_true.mean().reset_index()
    out.append("## 3.5\n" + md(t) + "\n\nR2 of true conditional mean (error of ignoring co-members):\n" + md(ref))

# ---------------------------------------------------------------- 3.4
r34 = load_dir(os.path.join(RD, "ch3", "34"))
if r34:
    df = pd.DataFrame(r34); df.to_csv(os.path.join(TB, "ch3_34_raw.csv"), index=False)
    cols = [(8, 2000, "d=8"), (64, 2000, "d=64"), (512, 2000, "d=512 (N=2000)"), (512, 500, "N=500 (d=512)"), (512, 10000, "N=10000 (d=512)")]
    tabs = {}
    for metric, lab in [("test_query", "single query, held-out"), ("test_odemean", "mean of 16 ODE samples, held-out"),
                        ("train_query", "single query, train")]:
        rows = []
        for name, nm in [("jit", "JiT"), ("ddpm", "DDPM")]:
            row = {"Denoiser": nm}
            for d, N, c in cols:
                sub = df[(df.d == d) & (df.N == N)]
                row[c] = ms(sub[f"{name}_{metric}"]) if len(sub) else "—"
            rows.append(row)
        rows.append({"Denoiser": "gap (train − held-out), JiT / DDPM", **{c: "" for _, _, c in cols}}) if False else None
        tabs[lab] = pd.DataFrame(rows)
        tabs[lab].to_csv(os.path.join(TB, f"ch3_34_{metric}.csv"), index=False)
    gap = []
    for name, nm in [("jit", "JiT"), ("ddpm", "DDPM")]:
        row = {"Denoiser": nm}
        for d, N, c in cols:
            sub = df[(df.d == d) & (df.N == N)]
            row[c] = ms(sub[f"{name}_test_query"] - sub[f"{name}_train_query"]) if len(sub) else "—"
        gap.append(row)
    out.append("## 3.4\n" + "\n\n".join(f"**{k}** (error vs true conditional mean / member variance)\n" + md(v) for k, v in tabs.items())
               + "\n\n**held-out − train gap (single query)**\n" + md(pd.DataFrame(gap)))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for a, metric, title in [(ax[0], "test_query", "Single clamped query"), (ax[1], "test_odemean", "Mean of 16 conditional samples")]:
        xs = np.arange(len(cols))
        for i, (name, nm) in enumerate([("jit", "JiT"), ("ddpm", "DDPM")]):
            m = [df[(df.d == d) & (df.N == N)][f"{name}_{metric}"].mean() for d, N, _ in cols]
            sd = [df[(df.d == d) & (df.N == N)][f"{name}_{metric}"].std() for d, N, _ in cols]
            a.bar(xs + (i - 0.5) * 0.38, m, 0.36, yerr=sd, color=C[i], label=nm, edgecolor="white", linewidth=2)
        a.set_xticks(xs); a.set_xticklabels([c for *_, c in cols], rotation=20, ha="right", fontsize=8)
        a.set_yscale("log"); a.set_title(title); a.set_ylabel("error / member variance")
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "ch3_34_jit_vs_ddpm.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- M1
m1 = j("m1")
if m1:
    df = pd.DataFrame(m1["rows"]); df.to_csv(os.path.join(TB, "m1_raw.csv"), index=False)
    df["setting"] = df["setting"] + " @t=" + df["t"].astype(str)
    g = df.groupby("setting", sort=False)
    t = pd.DataFrame({
        "setting": list(g.groups),
        "varpull learned/true mean": [f"{g.get_group(s).varpull_learned_mean.mean():.3f} / {g.get_group(s).varpull_true_mean.mean():.3f}" for s in g.groups],
        "varpull Pearson": [ms(g.get_group(s).varpull_pearson) for s in g.groups],
        "cos(pull, true pull, matched noise)": [ms(g.get_group(s).cos_true_pull_global) for s in g.groups],
        "cos(pull, true change)": [ms(g.get_group(s).cos_true_change_global) for s in g.groups],
        "E|g|^2 learned": [ms(g.get_group(s).pull_sq) for s in g.groups],
        "E|g|^2 true": [ms(g.get_group(s).true_pull_sq) for s in g.groups],
        "I(x_i;X_O) nats": [ms(g.get_group(s).mean_info_nats) for s in g.groups],
        "Spearman |g| vs pointwise info": [ms(g.get_group(s).spearman_pullnorm_pointinfo) for s in g.groups],
        "between-hyperedge diff / |g|": [ms(g.get_group(s).between_hyperedge_diff_rel) for s in g.groups],
        "shuffled |g| / real |g|": [ms(g.get_group(s).shuffled_pull_norm_ratio) for s in g.groups],
        "recovery gain real": [ms(g.get_group(s).recovery_gain_real) for s in g.groups],
        "recovery gain shuffled": [ms(g.get_group(s).recovery_gain_shuffled) for s in g.groups],
    })
    t.to_csv(os.path.join(TB, "m1.csv"), index=False)
    out.append(f"## M1\nSpearman across settings (E|g|^2 vs I), per t: {m1['spearman_across_settings']}\n" + md(t))

# ---------------------------------------------------------------- M2
m2 = j("m2")
if m2:
    meths = [("mean_agg", "Mean aggregation (HGNN) + trained read-out"), ("gauss_fit", "Linear, Gaussian fit"),
             ("phenom", "Hand-designed energy (PhenomNN-style)"), ("jdr_gd", "HyperJDR, gradient steps"),
             ("jdr_langevin", "HyperJDR, Langevin sampling"), ("internal", "Denoiser internal states + read-out (reference)"),
             ("observed", "Observations only")]
    flat = []
    for r in m2:
        for k, _ in meths:
            flat.append({"setting": r["setting"], "seed": r["seed"], "method": k, **{a: b for a, b in r[k].items() if not isinstance(b, (list, dict))}})
    df = pd.DataFrame(flat); df.to_csv(os.path.join(TB, "m2_raw.csv"), index=False)
    for st in ["none", "low", "medium", "high"]:
        rows = []
        for k, lab in meths:
            sub = df[(df.setting == st) & (df.method == k)]
            if len(sub):
                rows.append({"Method": lab, "Distance to complete features (NMSE)": ms(sub.nmse),
                             "Differences kept": ms(sub.diff_kept), "Valley weights (TV, lower better)": ms(sub.valley_tv)})
        t = pd.DataFrame(rows); t.to_csv(os.path.join(TB, f"m2_{st}.csv"), index=False)
        out.append(f"## M2 — separation {st} (ambiguous nodes per test graph: {df[(df.setting==st)].n_amb.mean():.0f})\n" + md(t))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    sts = ["none", "low", "medium", "high"]
    for i, (k, lab, c) in enumerate([("mean_agg", "Mean aggregation", C[0]), ("gauss_fit", "Gaussian fit", C[1]),
                                     ("phenom", "PhenomNN-style energy", C[3]), ("jdr_gd", "HyperJDR gradient steps", C[2])]):
        m = [df[(df.setting == s) & (df.method == k)].nmse.mean() for s in sts]
        ax.plot(sts, m, "-o", color=c, lw=2, ms=8, label=lab, mec="white", mew=2)
    ax.set_ylabel("NMSE to complete features"); ax.set_xlabel("separation between group types")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(PL, "m2_distance.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- M3
m3 = j("m3")
if m3:
    df = pd.DataFrame(m3); df.to_csv(os.path.join(TB, "m3_raw.csv"), index=False)
    g = df.groupby("setting", sort=False)
    t = pd.DataFrame({"Separation": list(g.groups),
                      "Gaussian gap (true)": [ms(g.get_group(s).gauss_gap_true) for s in g.groups],
                      "Gaussian gap (learned)": [ms(g.get_group(s).gauss_gap_learned) for s in g.groups],
                      "TC true (nats)": [ms(g.get_group(s).TC_true) for s in g.groups],
                      "TC learned (density read-out)": [ms(g.get_group(s).TC_learned) for s in g.groups],
                      "density gap held-out vs shuffled": [ms(g.get_group(s).density_gap_heldout_vs_shuffled) for s in g.groups],
                      "Valleys visited": [ms(g.get_group(s).valleys_visited) for s in g.groups],
                      "Gain over Gaussian fit (GD)": [ms(g.get_group(s).gain_over_gaussfit_gd) for s in g.groups],
                      "Gain over Gaussian fit (Langevin)": [ms(g.get_group(s).gain_over_gaussfit_langevin) for s in g.groups]})
    prof = pd.DataFrame({"Separation": list(g.groups),
                         "R2 true/learned": [f"{g.get_group(s).R2_true.mean():.3f} / {g.get_group(s).R2_learned.mean():.3f}" for s in g.groups],
                         "gamma true/learned": [f"{g.get_group(s).gamma_true.mean():.3f} / {g.get_group(s).gamma_learned.mean():.3f}" for s in g.groups],
                         "Omega true / Gaussian fit": [f"{g.get_group(s).Omega_true.mean():.3f} / {g.get_group(s).Omega_gaussfit.mean():.3f}" for s in g.groups],
                         "TC Gaussian fit (on arrival)": [f"{g.get_group(s).TC_gaussfit.mean():.3f}" for s in g.groups]})
    t.to_csv(os.path.join(TB, "m3.csv"), index=False); prof.to_csv(os.path.join(TB, "m3_profile.csv"), index=False)
    out.append("## M3\n" + md(t) + "\n\nProfile readings:\n" + md(prof))

# ---------------------------------------------------------------- M4
m4 = j("m4")
if m4:
    cv = pd.DataFrame(m4["convergence"]); cv.to_csv(os.path.join(TB, "m4_convergence.csv"), index=False)
    cost = pd.DataFrame(m4["cost"]); cost.to_csv(os.path.join(TB, "m4_cost.csv"), index=False)
    out.append(f"## M4\nslope log(rounds) vs log(kappa): plain {m4['slope_gd']:.3f}, heavy ball {m4['slope_hb']:.3f}\n"
               + md(cv) + "\n\n" + md(cost[["scale", "denoiser_calls", "time_s", "peak_mem_MB", "hgnn_2layer_time_s"]])
               + "\n\nlearned forces, rounds to 1e-3: " + str({k: v for k, v in m4.items() if k.startswith("learned")}))
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    cvs = cv.sort_values("kappa")
    ax.loglog(cvs.kappa, cvs.rounds_gd, "o", color=C[0], ms=8, mec="white", mew=2, label=f"plain steps (slope {m4['slope_gd']:.2f})")
    ax.loglog(cvs.kappa, cvs.rounds_hb, "o", color=C[1], ms=8, mec="white", mew=2, label=f"heavy ball (slope {m4['slope_hb']:.2f})")
    ax.set_xlabel("condition number κ"); ax.set_ylabel("rounds to 1e-6"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "m4_convergence.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- M5
m5 = j("m5")
if m5:
    df = pd.DataFrame(m5).drop(columns=["ideal_coef"]); df.to_csv(os.path.join(TB, "m5_raw.csv"), index=False)
    g = df.groupby("rho")
    t = pd.DataFrame({"Copy correlation ρ": list(g.groups), "Mean aggregation": ["66.7%"] * len(g.groups),
                      "HyperJDR": [f"{100*g.get_group(r).share_B_Bp_hyperjdr.mean():.1f}% ± {100*g.get_group(r).share_B_Bp_hyperjdr.std():.1f}" for r in g.groups],
                      "Ideal": [f"{100*g.get_group(r).share_ideal_formula.mean():.0f}%" for r in g.groups],
                      "J_B+J_B' / J_C": [f"{(g.get_group(r).J_B+g.get_group(r).J_Bp).mean():.3f} / {g.get_group(r).J_C.mean():.3f}" for r in g.groups]})
    t.to_csv(os.path.join(TB, "m5.csv"), index=False); out.append("## M5\n" + md(t))

# ---------------------------------------------------------------- T1
t1 = j("t1")
if t1:
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in t1])
    df.to_csv(os.path.join(TB, "t1_raw.csv"), index=False)
    g = df.groupby("rho", sort=False)
    t = pd.DataFrame({"ρ": list(g.groups), "MAE gain vs h(μ) smoothed": [ms(g.get_group(r).mae_vs_h_smoothed) for r in g.groups],
                      "MAE vs h(μ) raw ρ": [ms(g.get_group(r).mae_vs_h_raw) for r in g.groups],
                      "gain low/high μ (measured)": [f"{g.get_group(r).gain_low.mean():.3f} / {g.get_group(r).gain_high.mean():.3f}" for r in g.groups],
                      "h low/high (closed form)": [f"{g.get_group(r).h_s_low.mean():.3f} / {g.get_group(r).h_s_high.mean():.3f}" for r in g.groups],
                      "shape": [",".join(g.get_group(r)["shape"]) for r in g.groups],
                      "coupling sign from pulls": [",".join(map(str, g.get_group(r).coupling_sign)) for r in g.groups]})
    t.to_csv(os.path.join(TB, "t1.csv"), index=False); out.append("## T1\n" + md(t))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, rho in enumerate([0.2, 0.0, -0.3]):
        rr = [r for r in t1 if r["rho"] == rho]
        mu = np.array(rr[0]["mu"]); o = np.argsort(mu)
        gm = np.mean([r["gain"] for r in rr], 0)
        ax.plot(mu[o], np.array(rr[0]["h_smoothed"])[o], "-", color=C[i], lw=2, label=f"h(μ), ρ={rho}")
        ax.plot(mu[o], gm[o], "o", color=C[i], ms=4, alpha=0.7)
    ax.set_xlabel("structural frequency μ"); ax.set_ylabel("gain per mode"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("lines: closed form · dots: measured", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "t1_filter.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- T2
t2 = j("t2")
if t2:
    rows = []
    for r in t2["gauss"]:
        for src in ["learned", "oracle"]:
            for R, v in r[src].items():
                rows.append({"part": "gauss_ring", "seed": r["seed"], "spring": r["spring"], "forces": src, "R": int(R), **v})
    for r in t2["roles"]:
        for key in ["hyperjdr", "mean_aggregation"]:
            if key in r:
                for R, v in r[key].items():
                    rows.append({"part": "roles", "seed": r["seed"], "spring": r["spring"], "forces": key, "R": int(R), **v})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TB, "t2_raw.csv"), index=False)
    agg = df.groupby(["part", "forces", "spring", "R"], dropna=False).mean(numeric_only=True).reset_index()
    agg.to_csv(os.path.join(TB, "t2.csv"), index=False)
    comp = [r["complete"] for r in t2["roles"] if "complete" in r]
    out.append("## T2\n" + md(agg[agg.R.isin([1, 4, 16, 64])].drop(columns=["seed"])) +
               f"\n\ncomplete features: dirichlet {np.mean([c['dirichlet'] for c in comp]):.3f}, between roles {np.mean([c['between_roles'] for c in comp]):.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    sub = agg[agg.part == "roles"]
    for i, (f, sp, lab) in enumerate([("hyperjdr", True, "HyperJDR, with spring"), ("hyperjdr", False, "HyperJDR, no spring"),
                                      ("mean_aggregation", None, "repeated mean aggregation")]):
        s = sub[(sub.forces == f) & ((sub.spring == sp) if sp is not None else sub.spring.isna())]
        ax[0].plot(s.R, s.between_roles, "-o", color=C[i], lw=2, ms=6, label=lab)
        ax[1].plot(s.R, s.dirichlet, "-o", color=C[i], lw=2, ms=6, label=lab)
    for a, tt in zip(ax, ["mean distance between roles", "Dirichlet energy"]):
        a.set_xscale("log", base=2); a.set_xlabel("rounds"); a.set_title(tt)
    ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(PL, "t2_oversmoothing.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- T3
t3 = j("t3")
if t3:
    rows = []
    for r in t3:
        for R, v in r["rounds"].items():
            rows.append({"sigma": r["sigma"], "eps": r["eps"], "kind": r["kind"], "eps_over_m": r["eps_over_m"], "R": int(R), **v})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TB, "t3.csv"), index=False)
    df["within_bound"] = df.dev_from_errorfree_run <= df.eps_over_m * (1 + 1e-9)
    out.append("## T3\n" + md(df[df.R == 1000]) + f"\n\nall rounds within ε/m: {bool(df.within_bound.all())}")

# ---------------------------------------------------------------- T4, A1-A4
for nm in ["t4", "a1", "a2", "a4"]:
    r = j(nm)
    if r is None:
        continue
    if nm == "t4":
        df = pd.DataFrame(r).T.reset_index().rename(columns={"index": "structure"})
    elif nm == "a4":
        df = pd.concat([pd.DataFrame(r["exact"]).assign(kind="exact"), pd.DataFrame(r["learned"]).assign(kind="learned")])
    else:
        df = pd.DataFrame(r)
    df.to_csv(os.path.join(TB, f"{nm}.csv"), index=False)
    if nm == "a2":
        df = df.groupby("t", sort=False).mean(numeric_only=True).reset_index().drop(columns=["seed"])
    if nm == "a4" and "graph" in df:
        df = df.groupby(["kind", "graph", "rho"], dropna=False).mean(numeric_only=True).reset_index()
    out.append(f"## {nm.upper()}\n" + md(df))
a3 = j("a3")
if a3:
    df = pd.DataFrame(a3["table"]); df.to_csv(os.path.join(TB, "a3.csv"), index=False)
    pv = df.pivot(index="round", columns="hop", values="mean_resp")
    out.append("## A3 (mean response to a perturbation of 2.0 at hop 0)\n" + pv.reset_index().to_markdown(index=False))
    fig, ax = plt.subplots(figsize=(5, 3.3))
    for i, h in enumerate([1, 2, 3, 4]):
        if h in pv:
            ax.semilogy(pv.index, pv[h].clip(lower=1e-6), "-o", color=(C + ["#888888"])[i], lw=2, ms=6, label=f"{h} hyperedge(s) away")
    ax.set_xlabel("round"); ax.set_ylabel("mean response"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "a3_impulse.png"), dpi=150); plt.close(fig)

open(os.path.join(RD, "tables", "ALL_TABLES.md"), "w").write("\n\n".join(out))
print("\n\n".join(out))
