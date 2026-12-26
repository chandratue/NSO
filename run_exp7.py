"""Experiment 7: piezoelectric actuator data of Ayala et al. (2020), 150 V, 1 Hz.
The reference model (structure of Chandra et al. 2023) is identified on 2-6 s of the recording;
the measured test windows are 7-9 s, 6-8 s and 8-10 s.
Usage: python run_exp7.py SEED"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from nso import *

seed = int(sys.argv[1])
os.makedirs("results", exist_ok=True)
raw = pd.read_csv("data/hysteresis_v_150_1hz.csv", header=None).to_numpy()
t_all, d_all, v_all = raw[:, 1].astype(float), raw[:, 2].astype(float), raw[:, 3].astype(float)
fs = 5000

# Reference model, identified on 2-6 s
i0, i1 = 2 * fs, 6 * fs
d_sm = savgol_filter(d_all, 501, 3)
dd_sm = savgol_filter(d_all, 501, 3, deriv=1, delta=1 / fs)
dv_sm = savgol_filter(v_all, 501, 3, deriv=1, delta=1 / fs)
sl = slice(i0, i1, 20)
w, v, dv = d_sm[sl], v_all[sl], dv_sm[sl]
Th = np.column_stack([np.ones_like(w), w, v, dv, w * np.abs(w)])
c_gen = np.linalg.lstsq(Th, dd_sm[sl], rcond=None)[0]
gen_eq = "dd/dt = {:+.3f} {:+.3f} d {:+.3f} v {:+.3f} dv {:+.3f} d|d|".format(*c_gen)
print("reference model (2-6 s):", gen_eq)
f_gen = lambda s, v, dv: c_gen[0] + c_gen[1] * s + c_gen[2] * v + c_gen[3] * dv + c_gen[4] * s * np.abs(s)

# Simulated sine data
n, dt, n_burn = 100, 0.02, 50
t = np.arange(n) * dt
s_ext = (np.arange(n + n_burn) - n_burn) * dt
win = lambda a: (a * fs + 100 * np.arange(n)).astype(int)
idx_main = win(7)
phase = 2 * np.pi * t_all[idx_main[0]] - 46.2178545458
rng = np.random.default_rng(7)


def generate(num, a0, a1):
    A = rng.uniform(a0, a1, num)
    v_ext = A[:, None] * np.sin(2 * np.pi * s_ext + phase)[None, :]
    return v_ext, v_ext[:, n_burn:], integrate(f_gen, v_ext, s_ext)[:, n_burn:]


_, v_tr, d_tr = generate(1000, 0, 75)
_, v_s2, _ = generate(500, 0, 75)
ve_val, v_val, _ = generate(250, 0, 75)
ve_in, v_in, d_in = generate(1000, 0, 75)
ve_out, v_out, d_out = generate(1000, 75, 150)
meas = {f"Measured {a}-{a + 2} s": (v_all[win(a)][None], d_all[win(a)][None]) for a in (7, 6, 8)}

# Neural operators
out = dict(seed=seed, reference_model=gen_eq, metrics={}, cost={})
sets = {"Sine <=75 V": (v_in, d_in), "Sine 75-150 V": (v_out, d_out), **meas}
preds = {}
ops = {}
for name in ["FNO", "DON", "CNO"]:
    op = Operator(name, seed, v_scale=150.0).fit(v_tr, d_tr, t, verbose=False)
    ops[name] = op
    for k, (vv, dd) in sets.items():
        p = op.predict(vv, t)
        out["metrics"].setdefault(k, {})[name] = metrics(p, dd)
        preds[f"{name}|{k}"] = p[:10]
    out["cost"][name] = dict(train_s=op.train_time, params=op.n_params())
    print(name, {k: round(out["metrics"][k][name]["R"], 4) for k in sets})

# NSO
lib = Library(HYST)
fno = ops["FNO"]
t0 = time.time()
d_s2, d_val = fno.predict(v_s2, t), fno.predict(v_val, t)
Th2, tgt = lib(d_s2, v_s2, np.gradient(v_s2, t, axis=1)), np.gradient(d_s2, t, axis=1).ravel()
sim_ext = lambda xi, ve: integrate(model_rhs(lib, xi), ve, s_ext)[:, n_burn:]
ch, curve = select_lambda(lambda lam: stlsq(Th2, tgt, lam), sim_ext, ve_val, d_val)
out["nso"] = dict(equation=equation(lib, ch["xi"], "dd/dt"), lam=ch["lam"], nnz=ch["nnz"], xi=dict(zip(lib.names, ch["xi"])),
                  curve=[dict(lam=r["lam"], val=r["val"], nnz=r["nnz"]) for r in curve], stageII_s=time.time() - t0)
print("NSO:", out["nso"]["equation"])
for k, (ve, vv, dd) in {"Sine <=75 V": (ve_in, v_in, d_in), "Sine 75-150 V": (ve_out, v_out, d_out)}.items():
    p = sim_ext(ch["xi"], ve)
    out["metrics"][k]["NSO"] = metrics(p, dd); preds[f"NSO|{k}"] = p[:10]
for k, (vv, dd) in meas.items():
    p = integrate(model_rhs(lib, ch["xi"]), vv, t, y0=dd[:, 0])
    out["metrics"][k]["NSO"] = metrics(p, dd); preds[f"NSO|{k}"] = p
    pg = integrate(f_gen, vv, t, y0=dd[:, 0])
    out["metrics"][k]["Reference model"] = metrics(pg, dd)
for k, (vv, dd) in sets.items():
    preds[f"v|{k}"], preds[f"true|{k}"] = vv[:10], dd[:10]
print("NSO", {k: round(out["metrics"][k]["NSO"]["R"], 4) for k in sets})
save_json(out, f"results/exp7_seed{seed}.json")
np.savez_compressed(f"results/preds_exp7_seed{seed}.npz", **preds)
print("done")
