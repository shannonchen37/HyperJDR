# HyperJDR — synthetic experiments

Code and results of the synthetic experiments of **HyperJDR: Hypergraph Joint-Distribution Reasoning**. HyperJDR learns the joint distribution of the members of each hyperedge with a denoiser that predicts clean members (JiT), reads out from it what a hyperedge says about each member (the *pull*), and fills in every node by inference across the hypergraph.

The experiments run on generated data, where the right answers are known. They test how the joint distribution is learned (§3.4, §3.5) and how propagation with it behaves (M1–M6, T1–T4, A1–A4). Experiments on real datasets are not part of this repository.

Results at a glance: [`results/SUMMARY.md`](results/SUMMARY.md).

## Layout

```text
code/        all scripts; they import one another, so run them from this folder
results/     outputs: ch3/ and ch4/ raw JSON, extra/ follow-up checks,
             tables/ CSV summaries, plots/, SUMMARY.md
ckpt/ logs/  created on demand (trained denoisers, logs); not tracked
```

Paths resolve from the repository root; set `JDR_ROOT` to write elsewhere.

## Environment

```bash
conda env create -f environment.yml
conda activate hyperjdr
```

The reported runs used Python 3.12, PyTorch 2.14.1 (CUDA 12.6) and one NVIDIA RTX 3090 per job.

## Experiments

| ID | Question | Script | Results |
|---|---|---|---|
| §3.4 | Does clean prediction (JiT) learn the joint distribution better than noise prediction (DDPM) in high dimension? | `exp_ch3.py --exp 34`; width check in `checks_extra.py`; sampler check in `ddpm_sampler_check.py` | `results/ch3/34/`, `results/extra/W_*`, `results/ch3/34_sampler_check.json` |
| §3.5 | Does JiT trained on whole hyperedges learn the joint distribution, and node by node only the marginals? | `exp_ch3.py --exp 35` | `results/ch3/35/` |
| M1 | Do the pulls point the right way? | `exp_ch4.py m1` | `results/ch4/m1.json` |
| M2 | How do the filled-in features compare with other methods? | `exp_ch4.py m2` | `results/ch4/m2.json` |
| M3 | Can non-Gaussian dependence be measured, and does it predict the gain? | `exp_ch4.py m3` (or `m3_part.py` + `m3_merge.py`); O-information after training in `m3_omega.py` | `results/ch4/m3.json`, `results/ch4/m3_omega/` |
| M4 | Cost and convergence rate | `exp_ch4.py m4`, `m4_kappa.py`, `diag.py` | `results/ch4/m4.json`, `m4_kappa.json`, `diag_m4_t2.json` |
| M5 | Is repeated information counted once? | `exp_ch4.py m5` | `results/ch4/m5.json` |
| M6 | What do the several valleys give? | `m6_valleys.py` | `results/ch4/m6/` |
| T1 | Low-pass or high-pass filling in | `exp_ch4.py t1 t1b` | `results/ch4/t1.json`, `t1_t0.8.json` |
| T2 | Do more rounds over-smooth? | `exp_ch4.py t2`, `diag.py` | `results/ch4/t2.json`, `diag_m4_t2.json` |
| T3 | Do errors in the pulls stay bounded? | `exp_ch4.py t3` | `results/ch4/t3.json` |
| T4 | Structural balance with repelling members | `exp_ch4.py t4` | `results/ch4/t4.json` |
| A1 | No spurious dependence | `exp_ch4.py a1` | `results/ch4/a1.json` |
| A2 | The noise level of the pulls | `exp_ch4.py a2` | `results/ch4/a2.json` |
| A3 | How far information travels | `exp_ch4.py a3`; spring sweep in `checks_extra.py` | `results/ch4/a3.json`, `results/extra/R_*` |
| A4 | Cycles and the product of hyperedge factors | `exp_ch4.py a4` | `results/ch4/a4.json` |

Shared pieces: `common.py` (set Transformer denoiser, training, read-outs, inference), `gen.py` (generated hypergraphs), `train_ch4.py` (denoisers for M1–M6, T1–T4, A1–A4).

## Running

From `code/`:

```bash
# Chapter 03 experiments; split across GPUs with --part i --nparts n
python exp_ch3.py --exp 35
python exp_ch3.py --exp 34

# Denoisers for the remaining experiments (one process per GPU)
python train_ch4.py --part 0 --nparts 1

# M1–M5, T1–T4, A1–A4: name the experiments to run, or use run_ch4.sh for three GPUs
python exp_ch4.py m1 m2 m3 m4 m5 t1 t1b t2 t3 t4 a1 a2 a3 a4

# Follow-ups
python m3_omega.py 0 1
python m6_valleys.py 0 1
python checks_extra.py 0 1
python m4_kappa.py
python diag.py

# Tables and plots
python summarize.py ../results
```

Most scripts skip runs whose result file already exists, so an interrupted job can be restarted.
