#!/usr/bin/env python3
"""
Step 1 (Hybrid): Generate MyoLeg model with BOTH muscles AND motors.
=====================================================================

Keeps the original muscle model intact and ADDS 14 torque motors.
Result: 80 muscle actuators + 14 motor actuators = 94 total.

ctrl[0:80]  = muscle activations [0, 1]
ctrl[80:94] = motor torques [-1, 1]

Usage:
    python step1_generate_hybrid_model.py
"""

import os, sys, argparse


def get_simhive():
    try:
        import myosuite
        return os.path.join(myosuite.__path__[0], 'simhive', 'myo_sim')
    except ImportError:
        print("[ERROR] myosuite not installed"); sys.exit(1)


# Same joints and torques as the pure torque model
MOTOR_JOINTS = {
    'hip_flexion_r': 150, 'hip_adduction_r': 100, 'hip_rotation_r': 60,
    'knee_angle_r': 120, 'ankle_angle_r': 80,
    'subtalar_angle_r': 40, 'mtp_angle_r': 2,
    'hip_flexion_l': 150, 'hip_adduction_l': 100, 'hip_rotation_l': 60,
    'knee_angle_l': 120, 'ankle_angle_l': 80,
    'subtalar_angle_l': 40, 'mtp_angle_l': 2,
}


def generate(gear_scale=1.0):
    simhive = get_simhive()
    leg_dir = os.path.join(simhive, 'leg')
    orig_main = os.path.join(leg_dir, 'myolegs.xml')

    print("=" * 60)
    print("Step 1 (Hybrid): Muscles + Motors Model")
    print("=" * 60)

    # ── Read original XML (has muscles, DO NOT remove them) ──
    print(f"\nReading: {orig_main}")
    with open(orig_main, 'r', encoding='utf-8') as f:
        main = f.read()

    # ── Append motor actuators before </mujoco> ──
    main = main.replace('</mujoco>', '')
    main += '\n    <!-- Torque motors added for hybrid training -->\n'
    main += '    <actuator>\n'
    for jname, base_gear in MOTOR_JOINTS.items():
        gear = int(base_gear * gear_scale)
        main += (f'        <motor name="{jname}_motor" joint="{jname}" '
                 f'gear="{gear}" ctrllimited="true" ctrlrange="-1 1"/>\n')
    main += '    </actuator>\n\n</mujoco>\n'

    output_xml = os.path.join(leg_dir, 'myolegs_hybrid.xml')
    with open(output_xml, 'w', encoding='utf-8') as f:
        f.write(main)
    print(f"  Wrote: {output_xml}")

    # ── Verify ──
    print(f"\nVerifying...")
    import mujoco
    try:
        model = mujoco.MjModel.from_xml_path(output_xml)
    except Exception as e:
        print(f"\n[ERROR] Load failed: {e}")
        return None

    n_muscles = sum(1 for i in range(model.nu)
                    if model.actuator_dyntype[i] != 0)  # muscle actuators have dynamics
    n_motors = model.nu - n_muscles

    print(f"  nu = {model.nu}  (total actuators)")
    print(f"    muscles: {n_muscles}")
    print(f"    motors:  {n_motors}")
    print(f"  na = {model.na}  (activation states = muscles)")
    print(f"  nq = {model.nq},  nv = {model.nv}")

    ok = (n_muscles == 80 and n_motors == 14)
    if not ok:
        print(f"\n[ERROR] Expected 80 muscles + 14 motors, got {n_muscles} + {n_motors}")
        for i in range(model.nu):
            dyntype = model.actuator_dyntype[i]
            print(f"  [{i:2d}] {model.actuator(i).name:40s} dyntype={dyntype}")
        return None

    print(f"\n  Muscles (ctrl[0:{n_muscles}]):")
    for i in range(min(5, n_muscles)):
        print(f"    [{i:2d}] {model.actuator(i).name}")
    print(f"    ... ({n_muscles - 5} more)")

    print(f"\n  Motors (ctrl[{n_muscles}:{model.nu}]):")
    for i in range(n_muscles, model.nu):
        g = model.actuator_gear[i, 0]
        print(f"    [{i:2d}] {model.actuator(i).name:30s} gear={g:.0f} Nm")

    # Save path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path_file = os.path.join(script_dir, 'hybrid_model_path.txt')
    with open(path_file, 'w') as pf:
        pf.write(output_xml)
    print(f"\n  Saved: {path_file}")
    print(f"\n  SUCCESS!")
    print(f"  Phase 1: python step2_train_hybrid.py --mode motor --c3d 02_01.c3d")
    return output_xml


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gear_scale', type=float, default=1.0)
    generate(gear_scale=p.parse_args().gear_scale)
