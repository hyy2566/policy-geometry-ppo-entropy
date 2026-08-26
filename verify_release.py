#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_release.py — run from the release root:  python verify_release.py
Pure-JSON verification (no simulator needed): recomputes the paper tables from
the frozen results and asserts each value, printing PASS/FAIL per line.
"""
import glob, json, math, sys
import numpy as np

OK, BAD = [], []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    (OK if ok else BAD).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got {got:.4g}  want {want:.4g}  (tol {tol})")

def agg(vals):
    a = np.asarray(vals, float)
    return a.mean(), a.std(ddof=1)

print("== Table 1 (verify_table1_CANONICAL_FINAL.json; sample SD = population std * sqrt(3/2)) ==")
T1 = json.load(open("verify_table1_CANONICAL_FINAL.json"))
targets = {"motor": (9.49, 0.10), "override": (87.38, 0.29), "filter": (89.07, 0.16),
           "symtau": (88.73, 0.45), "beta": (15.28, 0.30)}
for cfg, (m, s) in targets.items():
    a = T1[cfg]["aggregate"]
    check(f"T1 {cfg} sat mean", a["sat_stoch_mean"], m, 0.005)
    check(f"T1 {cfg} sat sample-SD", a["sat_stoch_std"] * math.sqrt(1.5), s, 0.006)

print("== Table 2 (tanh_eval_* + 5% P01 from margin_myoleg) ==")
T2 = {"Hu": dict(P11=(71.42,1.29), P10=(60.72,2.23), ls=(0.8835,0.0499), R=(13829,635), Emu=(2.142,0.148)),
      "noent": dict(P11=(29.76,2.54), P10=(25.67,2.62), ls=(-0.6920,0.0110), R=(16011,55), Emu=(1.035,0.070)),
      "Ha": dict(P11=(18.83,0.28), P10=(11.62,0.56), ls=(-0.5748,0.0069), R=(15539,37), Emu=(0.716,0.002))}
for cond, tg in T2.items():
    fs = sorted(glob.glob(f"tanh_eval_{cond}_145M*.json"))
    js = [json.load(open(f)) for f in fs]
    for key, path, tol in [("P11", ("stochastic","same_state","sat_expected_prob"), (0.005,0.01)),
                           ("P10", ("stochastic","same_state","sat_mean_action"), (0.005,0.01)),
                           ("ls", ("log_std","log_std_mean"), (0.0005,0.001)),
                           ("R", ("stochastic","R_mean"), (0.5,1.0)),
                           ("Emu", ("stochastic","mean_abs_mu"), (0.001,0.002))]:
        def dig(j, p):
            o = j
            for k in p: o = o[k]
            return o
        m, s = agg([dig(j, path) for j in js])
        check(f"T2 {cond} {key} mean", m, tg[key][0], tol[0])
        check(f"T2 {cond} {key} SD", s, tg[key][1], tol[1])
MM = json.load(open("margin_myoleg.json"))["cells"]
for cond, key, tg in [("latent","P01",(51.80,1.48)), ("none","P01",(1.53,0.27)), ("executed","P01",(2.43,0.10))]:
    vals = [MM[f"{s}|{cond}"]["0.05"][key] for s in range(3)]
    m, sd = agg(vals)
    check(f"T2 {cond} P01(5%) mean", m, tg[0], 0.005)
    check(f"T2 {cond} P01(5%) SD", sd, tg[1], 0.006)

print("== Table 3 (dogeval final: P10 for all five conditions + full Ha row) ==")
def dog(cond, field_path):
    fs = sorted(glob.glob(f"dogeval_{cond}_s?.json"))
    out = []
    for f in fs:
        j = json.load(open(f))
        o = j
        for k in field_path: o = o[k]
        out.append(o)
    return agg(out)
for cond, tg in [("latent",(36.99,1.46)), ("none",(22.25,1.26)), ("executed",(1.91,0.66)),
                 ("l2",(1.60,0.25)), ("tanh2",(0.09,0.10))]:
    m, s = dog(cond, ("stochastic","same_state","P10"))
    check(f"T3 {cond} P10 mean", m, tg[0], 0.005); check(f"T3 {cond} P10 SD", s, tg[1], 0.006)
rat, _ = dog("executed", ("ratio_det_over_stoch",))
print(f"  [INFO] Dog Ha R_det/R_stoch mean = {rat:.3f} (paper: at or above one)")

print("== Gradient cosines ==")
for i, tg in enumerate([0.9877, 0.9881, 0.9855]):
    j = json.load(open(f"doggrad_executed_s{i}.json"))
    check(f"doggrad s{i} cos_ent mean", j["cos_ent"]["mean"], tg, 5e-4)
mus = [json.load(open(f))["cos_ent"]["mean"] for f in sorted(glob.glob("mugrad_Ha145_s*.json"))]
check("mugrad Ha cos_ent (10 buffers)", float(np.mean(mus)), 0.979, 1.5e-3)

print("== Table 1 Beta effective log-dispersion ==")
Bseeds = json.load(open("verify_table1_beta_FIXED2.json"))["beta"]["per_seed"]
m, s = agg([b["beta_log_state_mean_sigma_eff"] for b in Bseeds])
check("T1 Beta logdisp mean", m, -1.938, 0.002)
check("T1 Beta logdisp sample-SD", s, 0.008, 0.002)

print("== Table 3 full rows (logsig, R_stoch, R_det) ==")
T3FULL = {"latent": (-0.164, 0.113, 470.5, 47.2, 496.3, 59.3),
          "none": (-1.313, 0.071, 464.1, 73.5, 470.2, 82.5),
          "tanh2": (-1.459, 0.048, 483.9, 48.2, 455.4, 52.1),
          "l2": (-1.518, 0.040, 465.1, 39.4, 473.8, 32.3),
          "executed": (-0.918, 0.086, 594.4, 34.0, 643.2, 58.4)}
for cond, (lm, lsd, rm, rs, dm, ds) in T3FULL.items():
    m, s = dog(cond, ("log_std", "mean"))
    check(f"T3 {cond} logsig mean", m, lm, 0.002); check(f"T3 {cond} logsig SD", s, lsd, 0.002)
    m, s = dog(cond, ("stochastic", "R_mean"))
    check(f"T3 {cond} R mean", m, rm, 0.6); check(f"T3 {cond} R SD", s, rs, 0.6)
    m, s = dog(cond, ("deterministic", "R_mean"))
    check(f"T3 {cond} R_det mean", m, dm, 0.6); check(f"T3 {cond} R_det SD", s, ds, 0.6)

print("== dogeval vs margin_dog 5%-cell cross-consistency ==")
MD = json.load(open("margin_dog.json"))["cells"]
nok = nall = 0
for cond in ("latent", "none", "executed"):
    for s_ in range(3):
        jj = json.load(open(f"dogeval_{cond}_s{s_}.json"))["stochastic"]["same_state"]
        for q in ("P11", "P01"):
            nall += 1
            nok += int(abs(jj[q] - MD[f"{s_}|{cond}"]["0.05"][q]) < 5e-3)
print(f"  [{'PASS' if nok == nall else 'FAIL'}] {nok}/{nall} cells equal within 5e-3")
(OK if nok == nall else BAD).append("xdm")

print("== Script provenance ties (recorded sha12 == released file) ==")
import hashlib as _hl
_sha12 = lambda fn: _hl.sha256(open(fn, "rb").read()).hexdigest()[:12]
def _rec_shas(obj, keypart):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if keypart in k.lower() and isinstance(v, str) and len(v) >= 12:
                out.add(v[:12])
            out |= _rec_shas(v, keypart)
    elif isinstance(obj, list):
        for v in obj:
            out |= _rec_shas(v, keypart)
    return out
TIES = [("tanh_eval_Hu_145M.json", "script", "eval_tanh_checkpoints.py"),
        ("dogeval_executed_s0.json", "script", "eval_dog_checkpoints.py"),
        ("doggrad_executed_s0.json", "script", "diagnose_dog_mu_sigma_gradients.py"),
        ("margin_myoleg.json", "script", "margin_sensitivity.py"),
        ("common_state_dog.json", "script", "common_state_dog.py"),
        ("clipdecomp_filter_seed0.json", "script", "decompose_clip_boundary.py"),
        ("motor_margin_s0.json", "eval_core", "myoleg_eval_core.py"),
        ("verify_table1_CANONICAL_FINAL.json", "eval_core", "myoleg_eval_core.py")]
for jf, key, script in TIES:
    try:
        rec = _rec_shas(json.load(open(jf)), key)
        got = _sha12(script)
        ok = (got in rec) if rec else None
        if ok is None:
            print(f"  [SKIP] {jf}: no '{key}' sha field")
        else:
            print(f"  [{'PASS' if ok else 'FAIL'}] {jf} [{key}] recorded {sorted(rec)} vs {script} = {got}")
            (OK if ok else BAD).append("tie:" + jf)
    except FileNotFoundError:
        print(f"  [SKIP] {jf} absent")

print("== Figure 6 temporal metrics (dogeval temporal_secondary) ==")
def _tkey(d, *frags):
    for k in d:
        if all(f in k.lower() for f in frags):
            return k
    return None
_ts0 = json.load(open("dogeval_executed_s0.json"))["stochastic"]["temporal_secondary"]
KF = _tkey(_ts0, "flip"); KV = _tkey(_ts0, "abs") or _tkey(_ts0, "var") or _tkey(_ts0, "delta") or _tkey(_ts0, "diff")
KD = _tkey(_ts0, "dwell")
print(f"  [keys] flip={KF}  variation={KV}  dwell={KD}")
F6 = {"latent": (4.711, 2.273, 0.7140), "none": (0.821, 0.682, 0.6357), "executed": (0.055, 0.011, 0.4678)}
for cond, (fs, fd, dv) in F6.items():
    def tavg(mode, key):
        return float(np.mean([json.load(open(f"dogeval_{cond}_s{s_}.json"))[mode]["temporal_secondary"][key]
                              for s_ in range(3)]))
    check(f"F6 {cond} stoch flip Hz", tavg("stochastic", KF), fs, 0.005)
    check(f"F6 {cond} det flip Hz", tavg("deterministic", KF), fd, 0.005)
    check(f"F6 {cond} det action variation", tavg("deterministic", KV), dv, 0.001)
    if KD:
        print(f"  [INFO] {cond} stoch near-boundary dwell = {tavg('stochastic', KD):.3f} steps")

print("== Latent-box incidence and motor dual thresholds ==")
hb = [json.load(open(f)) for f in sorted(glob.glob("latent_box_*tanhenv*.json"))]
m, s = agg([100*j["component_rate_analytic"] for j in hb]); check("latent-box Hu comp%", m, 3.9, 0.06); check("latent-box Hu comp% SD", s, 0.7, 0.06)
m, s = agg([100*j["step_any_rate_analytic"] for j in hb]); check("latent-box Hu step%", m, 95.9, 0.06)
ne = max(json.load(open(f))["component_rate_analytic"] for f in glob.glob("latent_box_*noent*.json"))
print(f"  [{'PASS' if ne <= 1.1e-9 else 'FAIL'}] latent-box noent max <= 1.1e-9: {ne:.2e}"); (OK if ne<=1.1e-9 else BAD).append("nb")
ha = max(json.load(open(f))["component_rate_analytic"] for f in glob.glob("latent_box_*tanhHa*.json"))
print(f"  [{'PASS' if ha == 0.0 else 'FAIL'}] latent-box Ha == 0: {ha}"); (OK if ha==0 else BAD).append("hb")
mm = [json.load(open(f)) for f in sorted(glob.glob("motor_margin_s?.json"))]
m, s = agg([j["pct_ge_090"] for j in mm]); check("motor |a|>=0.90 mean", m, 10.12, 0.005); check("motor |a|>=0.90 SD", s, 0.06, 0.006)
for j in mm:
    okr = 9.3 <= j["pct_ge_095"] <= 9.7
    print(f"  [{'PASS' if okr else 'FAIL'}] motor {j['seed']} pct_ge_095 in [9.3,9.7]: {j['pct_ge_095']:.3f}")
    (OK if okr else BAD).append("mx")

print("== Margin ordering 48/48 (P11 and P10, both tasks, all margins, all seeds) ==")
n_ok = n_all = 0
for fn, conds in [("margin_myoleg.json",("latent","none","executed")), ("margin_dog.json",("latent","none","executed"))]:
    C = json.load(open(fn))["cells"]
    for s in range(3):
        for mg in ("0.01","0.025","0.05","0.1"):
            for q in ("P11","P10"):
                v = [C[f"{s}|{c}"][mg][q] for c in conds]
                n_all += 1; n_ok += int(v[0] > v[1] > v[2])
print(f"  [{'PASS' if n_ok==n_all==48 else 'FAIL'}] ordering held {n_ok}/{n_all}"); (OK if n_ok==n_all==48 else BAD).append("mg")

print("== Fig. 4B late-checkpoint ordering (nine of nine) ==")
if not glob.glob("dogeval_latent_s0_at*.json"):
    print("  [SKIP] no _at*.json present (verify after regeneration)")
else:
    n_ok = n = 0
    for st in ("2015232", "2519040", "3000320"):
        for s in range(3):
            try:
                v = [json.load(open(f"dogeval_{c}_s{s}_at{st}.json"))["stochastic"]["same_state"]["P11"]
                     for c in ("latent", "none", "executed")]
            except FileNotFoundError:
                continue
            n += 1; n_ok += int(v[0] > v[1] > v[2])
    ok = (n == 9 and n_ok == 9)
    print(f"  [{'PASS' if ok else 'FAIL'}] P11 ordering held {n_ok}/{n} (expect 9/9)")
    (OK if ok else BAD).append("late9")

print("=" * 60)
print(f"TOTAL: {len(OK)} PASS, {len(BAD)} FAIL")
sys.exit(1 if BAD else 0)
