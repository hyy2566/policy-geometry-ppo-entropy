"""
Sanity check: verify symmetric tau modification works correctly.

Tests two paths:
  1. In-place patch model.actuator_dynprm (simple, no XML changes)
  2. Generate symmetric tau XML (clean, isolated)

Both should produce identical activation dynamics at given (tau_act, tau_deact).

Usage:
    python sanity_check_symmetric_tau.py
"""
import os
import sys
import numpy as np
import mujoco

sys.path.insert(0, r'.')


def test_in_place_patch():
    """Test 1: patch dynprm in-place after model load."""
    print("=" * 70)
    print("TEST 1: In-place patch of model.actuator_dynprm")
    print("=" * 70)

    from myoleg_hybrid_env import MyoLegHybridEnv

    env = MyoLegHybridEnv(c3d_path='02_01.c3d', mode='motor')

    print(f"\nModel info:")
    print(f"  nu (total actuators):  {env.model.nu}")
    print(f"  n_muscles:             {env.n_muscles}")

    # Inspect muscle 0 before patch
    print(f"\n[Before patch] muscle 0 ({env.model.actuator(0).name}):")
    print(f"  dyntype:    {env.model.actuator_dyntype[0]}")
    print(f"  dynprm[0]:  {env.model.actuator_dynprm[0, :8]}")

    # Reset and run uncontrolled steps to baseline
    obs, info = env.reset(seed=0)
    initial_act = env.data.act[0]
    print(f"  Initial act[0] after reset: {initial_act:.4f}")

    # Patch: set τ_act = τ_deact = 25 ms for all 80 muscles
    tau_value = 0.025
    print(f"\n[Patching] All 80 muscles → τ_act = τ_deact = {tau_value*1000:.0f} ms")
    for i in range(env.n_muscles):
        env.model.actuator_dynprm[i, 0] = tau_value
        env.model.actuator_dynprm[i, 1] = tau_value

    print(f"\n[After patch] muscle 0 dynprm[0]:")
    print(f"  {env.model.actuator_dynprm[0, :8]}")

    # Reset to clean state, then test activation rise
    obs, info = env.reset(seed=0)
    env.data.ctrl[:] = 0.0
    env.data.ctrl[0] = 1.0  # Excite muscle 0 to ctrl=1
    env.data.act[0] = 0.0    # Force activation start at 0

    print(f"\n[Activation rise test] ctrl=1.0, integrating with mj_step...")
    print(f"  step | sim time | act[0]")

    timestep = env.model.opt.timestep
    print(f"  Integration timestep: {timestep*1000:.2f} ms")

    n_steps_per_tau = int(round(tau_value / timestep))
    print(f"  Steps per τ ({tau_value*1000:.0f} ms): {n_steps_per_tau}")

    times = []
    acts = []
    for step in range(200):
        mujoco.mj_step(env.model, env.data)
        sim_time = (step + 1) * timestep
        times.append(sim_time)
        acts.append(env.data.act[0])

    # Print key time points
    for n in [n_steps_per_tau, 2 * n_steps_per_tau, 3 * n_steps_per_tau, 5 * n_steps_per_tau]:
        if n - 1 < len(acts):
            t = times[n - 1] * 1000  # ms
            a = acts[n - 1]
            # First-order ODE: a(t) = 1 - exp(-t/τ); at t=τ → 0.632, at 2τ → 0.865
            expected = 1 - np.exp(-t / 1000 / tau_value)
            ok = "✓" if abs(a - expected) < 0.05 else "✗"
            print(f"  {n:>4} | {t:>6.1f} ms | {a:.4f}  (expected ~{expected:.3f}) {ok}")

    if abs(acts[n_steps_per_tau - 1] - (1 - 1/np.e)) < 0.05:
        print(f"\n  ✓ In-place patch WORKS — activation rises with correct τ = {tau_value*1000:.0f} ms")
    else:
        print(f"\n  ✗ WARNING: activation does not rise as expected. In-place patch may not work.")

    return env, tau_value


def test_xml_modification():
    """Test 2: generate symmetric XML and load it."""
    print("\n\n" + "=" * 70)
    print("TEST 2: Generate symmetric-τ XML and load it")
    print("=" * 70)

    src_path = r'<path-to-your-myosuite-install>\simhive\myo_sim\leg\myolegs_hybrid.xml'

    if not os.path.exists(src_path):
        # try alternates
        alts = [
            r'<path-to-your-myosuite-install>\simhive\myo_sim\leg\myolegs.xml',
        ]
        for a in alts:
            if os.path.exists(a):
                src_path = a
                break
    if not os.path.exists(src_path):
        print(f"  ✗ Cannot find hybrid XML")
        return

    print(f"\n  Reading: {src_path}")
    with open(src_path, 'r', encoding='utf-8', errors='ignore') as f:
        xml_content = f.read()

    print(f"  XML size: {len(xml_content):,} bytes")

    # Try to find muscle dynamics tags
    import re

    # Pattern 1: <general dyntype="muscle" dynprm="..." />
    p1 = re.findall(r'<general[^>]*dyntype="muscle"[^>]*dynprm="([^"]+)"', xml_content)
    # Pattern 2: timeconst="..."  (older muscle tag)
    p2 = re.findall(r'timeconst="([^"]+)"', xml_content)
    # Pattern 3: <muscle ... range="0.01 0.04" />  (alternate naming)
    p3 = re.findall(r'<muscle[^>]*timeconst="([^"]+)"', xml_content)
    # Pattern 4: dynprm anywhere
    p4 = re.findall(r'dynprm="([^"]+)"', xml_content)

    print(f"\n  Pattern matches:")
    print(f"    <general dyntype=\"muscle\" dynprm=\"...\">: {len(p1)}")
    print(f"    timeconst=\"...\":                          {len(p2)}")
    print(f"    <muscle timeconst=\"...\">:                 {len(p3)}")
    print(f"    dynprm=\"...\" (any):                       {len(p4)}")

    if p1:
        print(f"\n  First 3 dynprm values (general+muscle):")
        for v in p1[:3]:
            print(f"    {v}")
    if p4:
        print(f"\n  First 3 dynprm values (any):")
        for v in p4[:3]:
            print(f"    {v}")
    if p2:
        print(f"\n  First 3 timeconst values:")
        for v in p2[:3]:
            print(f"    {v}")

    # Show a window of XML around first muscle tag
    for kw in ['dyntype="muscle"', 'timeconst=', '<muscle', 'soleus_r']:
        idx = xml_content.find(kw)
        if idx >= 0:
            start = max(0, idx - 200)
            end = min(len(xml_content), idx + 500)
            print(f"\n  Window around '{kw}' (first occurrence):")
            print(f"  ─" * 50)
            print(xml_content[start:end])
            print(f"  ─" * 50)
            break


if __name__ == '__main__':
    env, tau = test_in_place_patch()
    test_xml_modification()
    print("\n\nDone. Tell me the output and I'll write the symmetric tau training script.")
