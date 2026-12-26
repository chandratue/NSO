"""Experiments 5a (noisy data) and 5b (noisy low-fidelity data) on the system of Experiment 1.
Usage: python run_exp5ab.py {a|b} SEED"""
import os, sys, time
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import make_smoothing_spline
from sklearn.linear_model import Lasso
from nso import *

case, seed = sys.argv[1], int(sys.argv[2])
os.makedirs("results", exist_ok=True)
D = make_data(1)
rng = np.random.default_rng(100 + seed)
lib = Library(HYST)
tests = ["test_sine", "test_rbf", "test_matern"]
grad = lambda x, t: np.gradient(x, t, axis=1)
sim = lambda xi, v: integrate(model_rhs(lib, xi), v)

# Labelled data
if case == "a":  # 20% noise, 100 points
    t_lab = T_GRID
    v_lab = D["v_train"]
    d_lab = D["d_train"] * (1 + 0.2 * rng.standard_normal(D["d_train"].shape))
else:  # 20% noise, every 5th point (20 points)
    t_lab = T_GRID[::5]
    v_lab = D["v_train"][:, ::5]
    d_lab = D["d_train"][:, ::5] * (1 + 0.2 * rng.standard_normal((len(v_lab), len(t_lab))))
idx = np.searchsorted(T_GRID, t_lab)


def traj_err(xi, v_full, d_obs):
    """Error of the integrated model at the observed time points."""
    return rel_err(sim(xi, v_full)[:, idx], d_obs) if np.any(xi) else np.inf


def choose(fit, v_full, d_obs):
    res = [dict(lam=l, xi=fit(l)) for l in LAM_GRID]
    for r in res:
        r["val"], r["nnz"] = traj_err(r["xi"], v_full, d_obs), int(np.count_nonzero(r["xi"]))
    best = min(r["val"] for r in res)
    ok = [r for r in res if r["val"] <= 1.5 * best]
    return max(ok, key=lambda r: r["lam"]) if np.isfinite(best) else res[0]


def strong_fit(s, v, t, solver=stlsq):
    Th, tgt = lib(s, v, grad(v, t)), grad(s, t).ravel()
    return lambda lam: solver(Th, tgt, lam)


def lasso_solver(Th, y, lam):
    cn = np.linalg.norm(Th, axis=0); cn[cn == 0] = 1
    yn = np.linalg.norm(y)
    m = Lasso(alpha=lam * 1e-3, fit_intercept=False, max_iter=20000).fit(Th / cn, y / yn)
    return m.coef_ * yn / cn


def ensemble_solver(Th, y, lam, nt, n_bags=50):
    """E-SINDy (Fasel et al. 2022): bagging over trajectories, median coefficients."""
    B = Th.shape[0] // nt
    r = np.random.default_rng(seed)
    X = []
    for _ in range(n_bags):
        tr = r.integers(0, B, B)
        rows = (tr[:, None] * nt + np.arange(nt)[None, :]).ravel()
        X.append(stlsq(Th[rows], y[rows], lam))
    X = np.array(X)
    xi = np.median(X, axis=0)
    xi[(X != 0).mean(0) < 0.6] = 0
    return xi


def weak_fit(s, v, t, K=15, width=0.25, p=4):
    """Weak form (Messenger & Bortz 2021) with K compactly supported test functions."""
    centers = np.linspace(width / 2, t[-1] - width / 2, K)
    rows_G, rows_b = [], []
    dvv = grad(v, t)
    for c in centers:
        a, b = c - width / 2, c + width / 2
        tt = np.clip(t, a, b)
        phi = ((tt - a) * (b - tt)) ** p / (width / 2) ** (2 * p)
        dphi = p * ((tt - a) * (b - tt)) ** (p - 1) * ((b - tt) - (tt - a)) / (width / 2) ** (2 * p)
        phi[(t < a) | (t > b)] = 0; dphi[(t < a) | (t > b)] = 0
        Th = lib(s, v, dvv).reshape(s.shape[0], len(t), -1)
        rows_G.append(np.trapezoid(phi[None, :, None] * Th, t, axis=1))
        rows_b.append(-np.trapezoid(dphi[None, :] * s, t, axis=1))
    G, bb = np.concatenate(rows_G), np.concatenate(rows_b)
    return lambda lam: stlsq(G, bb, lam)


out = dict(case=case, seed=seed, methods={})
v_full = D["v_train"]
t0 = time.time()

# Baselines
base = {}
base["Lasso"] = strong_fit(d_lab, v_lab, t_lab, lasso_solver)
base["SINDy"] = strong_fit(d_lab, v_lab, t_lab)
d_sg = savgol_filter(d_lab, 11, 3, axis=1) if case == "a" else savgol_filter(d_lab, 5, 2, axis=1)
base["SG-SINDy"] = strong_fit(d_sg, v_lab, t_lab)
base["E-SINDy"] = strong_fit(d_sg, v_lab, t_lab, lambda Th, y, lam: ensemble_solver(Th, y, lam, len(t_lab)))
if case == "b":
    d_sp = np.array([make_smoothing_spline(t_lab, di)(T_GRID) for di in d_lab])
    base["Spline-SINDy"] = strong_fit(d_sp, D["v_train"], T_GRID)
base["Weak-SINDy"] = weak_fit(d_lab, v_lab, t_lab)

for name, fit in base.items():
    t1 = time.time()
    ch = choose(fit, v_full, d_lab)
    out["methods"][name] = dict(equation=equation(lib, ch["xi"], "dd/dt"), lam=ch["lam"], nnz=ch["nnz"],
                                xi=dict(zip(lib.names, ch["xi"])), fit_s=time.time() - t1,
                                test={k: metrics(sim(ch["xi"], D["v_" + k]), D["d_" + k]) for k in tests})
    print(name, out["methods"][name]["equation"], {k: round(v["R"], 4) for k, v in out["methods"][name]["test"].items()})

# NSO
t1 = time.time()
fno = Operator("FNO", seed, n=len(t_lab), modes=min(32, len(t_lab) // 2 + 1)).fit(v_lab, d_lab, t_lab, verbose=False)
fno_time = time.time() - t1
out["methods"]["FNO"] = dict(test={k: metrics(fno.predict(D["v_" + k][:, idx], t_lab), D["d_" + k][:, idx]) for k in tests})
print("FNO", {k: round(v["R"], 4) for k, v in out["methods"]["FNO"]["test"].items()})

t1 = time.time()
d_val = fno.predict(D["v_val"][:, idx], t_lab)
d_hat = fno.predict(D["v_s2"][:, idx], t_lab)
ch = choose(weak_fit(d_hat, D["v_s2"][:, idx], t_lab), D["v_val"], d_val)
out["methods"]["NSO"] = dict(equation=equation(lib, ch["xi"], "dd/dt"), lam=ch["lam"], nnz=ch["nnz"],
                             xi=dict(zip(lib.names, ch["xi"])), fit_s=time.time() - t1 + fno_time,
                             test={k: metrics(sim(ch["xi"], D["v_" + k]), D["d_" + k]) for k in tests})
print("NSO", out["methods"]["NSO"]["equation"], {k: round(v["R"], 4) for k, v in out["methods"]["NSO"]["test"].items()})

preds = dict(lab_v=v_lab[10:20], lab_d=d_lab[10:20], lab_t=t_lab)
for k in tests:
    preds[f"NSO_{k}"] = sim(ch["xi"], D["v_" + k])[10:20]
    preds[f"true_{k}"] = D["d_" + k][10:20]
    preds[f"v_{k}"] = D["v_" + k][10:20]
save_json(out, f"results/noise_{case}_seed{seed}.json")
np.savez_compressed(f"results/preds_noise_{case}_seed{seed}.npz", **preds)
print("done", case, seed, time.time() - t0)
