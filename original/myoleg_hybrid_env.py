#!/usr/bin/env python3
"""
MyoLeg Hybrid Environment
==========================

Same physical model with BOTH muscles (80) and motors (14).
Two training modes:

  Mode 'motor':  Phase 1 — action=14-dim motors, muscles passive (activation=0)
  Mode 'muscle': Phase 2 — action=80-dim muscles, frozen teacher provides decaying motor support

Usage:
  Phase 1: env = MyoLegHybridEnv(mode='motor', c3d_path='02_01.c3d')
  Phase 2: env = MyoLegHybridEnv(mode='muscle', c3d_path='02_01.c3d',
                                  teacher_path='checkpoints/motor_final.zip',
                                  decay_steps=10_000_000)
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# Reuse C3D processing and constants from v3 env
from myoleg_torque_env_v3 import (
    C3DGaitData, get_gait_data,
    TRACKED_JOINTS, MONITORED_JOINTS, ALL_JOINTS, FOOT_BODIES,
    REWARD_WEIGHTS,
    MASS_SIGMA_Q, MASS_SIGMA_EE, MASS_W_Q, MASS_W_V,
)


class MyoLegHybridEnv(gym.Env):
    """
    Hybrid muscle+motor environment for progressive transfer.

    Physical model: 80 muscle actuators + 14 motor actuators = 94 total.
      ctrl[0:80]  = muscle activations [0, 1]
      ctrl[80:94] = motor torques [-1, 1]

    Mode 'motor':
      - Action space: 14-dim (motor torques)
      - Muscles set to 0 (passive forces still present)
      - Trains a torque policy in the presence of muscle passive dynamics

    Mode 'muscle':
      - Action space: 80-dim (muscle activations)
      - Frozen teacher motor policy provides decaying support
      - motor_ratio decays linearly from 1.0 to 0.0 over decay_steps
      - When motor_ratio=0, pure muscle control achieved
    """

    MAX_EPISODE_STEPS = 1000

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        mode='motor',           # 'motor' or 'muscle'
        xml_path=None,
        c3d_path=None,
        teacher_path=None,      # path to trained motor policy (for mode='muscle')
        decay_steps=10_000_000, # steps to fully decay motor support
        min_height=0.8,
        max_rot=0.8,
        frame_skip=4,
        render_mode=None,
    ):
        super().__init__()
        assert mode in ('motor', 'muscle'), f"mode must be 'motor' or 'muscle', got {mode}"
        self.mode = mode

        # ── Find hybrid model XML ──
        if xml_path is None:
            xml_path = self._find_model()

        # ── Find C3D ──
        if c3d_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            for p in [os.path.join(script_dir, 'data', '02_01.c3d'),
                      os.path.join(script_dir, '02_01.c3d')]:
                if os.path.exists(p):
                    c3d_path = p
                    break
            if c3d_path is None:
                raise FileNotFoundError("C3D file not found")

        self.gait_data = get_gait_data(c3d_path)

        # ── Load MuJoCo model ──
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip

        # ── Detect actuator layout ──
        # Muscles have dynamics (dyntype != 0), motors don't
        self.n_muscles = sum(1 for i in range(self.model.nu)
                            if self.model.actuator_dyntype[i] != 0)
        self.n_motors = self.model.nu - self.n_muscles
        self.muscle_idx = slice(0, self.n_muscles)
        self.motor_idx = slice(self.n_muscles, self.model.nu)

        print(f"  Hybrid model: {self.n_muscles} muscles + {self.n_motors} motors")
        assert self.n_muscles == 80 and self.n_motors == 14, \
            f"Expected 80+14, got {self.n_muscles}+{self.n_motors}"

        # ── Parameters ──
        self.min_height = min_height
        self.max_rot = max_rot
        self.steps = 0
        self.accumulated_phase = 0.0

        # ── Teacher (for muscle mode) ──
        self.teacher = None
        self.decay_steps = decay_steps
        self._global_steps = 0  # total steps across all episodes

        if mode == 'muscle':
            if teacher_path is None:
                raise ValueError("mode='muscle' requires teacher_path")
            from stable_baselines3 import SAC
            self.teacher = SAC.load(teacher_path)
            self.teacher.policy.eval()
            print(f"  Teacher loaded: {teacher_path}")
            print(f"  Motor decay: {decay_steps} steps to fully remove")

        # ── Cache body IDs ──
        def bid(name):
            i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert i >= 0, f"Body '{name}' not found"
            return i

        self.pelvis_bid = bid('pelvis')
        self.torso_bid = bid('torso')
        self.talus_r_bid = bid('talus_r')
        self.talus_l_bid = bid('talus_l')

        self.foot_body_ids = []
        for bname in FOOT_BODIES:
            b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if b >= 0:
                self.foot_body_ids.append(b)

        # ── Joint mappings ──
        self._joint_name2qposadr = {}
        self._joint_name2id = {}
        self._joint_name2dofadr = {}
        for jid in range(self.model.njnt):
            name = self.model.joint(jid).name
            self._joint_name2qposadr[name] = self.model.jnt_qposadr[jid]
            self._joint_name2id[name] = jid
            self._joint_name2dofadr[name] = self.model.jnt_dofadr[jid]

        # ── Reference state ──
        self.init_qpos = self.model.key_qpos[0].copy()
        self.target_rot = self.init_qpos[3:7].copy()
        self.phase_per_step = self.dt / self.gait_data.cycle_duration
        self.target_vel = self.gait_data.c3d_walking_speed

        # ── Calibrate ──
        self._standing_pelvis_height = self._calibrate_pelvis_height()
        self.ankle_ref = self._calibrate_ankle_refs()

        # ── Action space ──
        if mode == 'motor':
            self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_motors,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(0.0, 1.0, shape=(self.n_muscles,), dtype=np.float32)

        # ── Observation space ──
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos
        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)

        self.render_mode = render_mode
        self._viewer = None

    # ══════════════════════════════════════════════════════════
    # Model path
    # ══════════════════════════════════════════════════════════

    @staticmethod
    def _find_model():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        path_file = os.path.join(script_dir, 'hybrid_model_path.txt')
        if os.path.exists(path_file):
            with open(path_file) as f:
                return f.read().strip()
        try:
            import myosuite
            return os.path.join(myosuite.__path__[0], 'simhive', 'myo_sim',
                                'leg', 'myolegs_hybrid.xml')
        except ImportError:
            pass
        raise FileNotFoundError("Hybrid model not found. Run step1_generate_hybrid_model.py first.")

    # ══════════════════════════════════════════════════════════
    # Calibration (same as v3)
    # ══════════════════════════════════════════════════════════

    def _calibrate_pelvis_height(self):
        orig_qpos = self.data.qpos.copy()
        orig_qvel = self.data.qvel.copy()

        init_angles = self.gait_data.get_joint_angles_at_cycle_idx(0)
        for name, angle in init_angles.items():
            if name in self._joint_name2qposadr:
                qi = self._joint_name2qposadr[name]
                jid = self._joint_name2id.get(name)
                if jid is not None and self.model.jnt_limited[jid]:
                    angle = np.clip(angle, *self.model.jnt_range[jid])
                self.data.qpos[qi] = angle

        for name in MONITORED_JOINTS:
            if name in self._joint_name2qposadr:
                self.data.qpos[self._joint_name2qposadr[name]] = 0.0

        self.data.qpos[2] = 1.0
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

        lowest_z = min(self.data.xpos[b][2] for b in self.foot_body_ids) if self.foot_body_ids else 0.0
        calibrated = max(1.0 + (0.005 - lowest_z), 0.92)

        self.data.qpos[:] = orig_qpos
        self.data.qvel[:] = orig_qvel
        mujoco.mj_forward(self.model, self.data)

        print(f"  Calibrated pelvis height: {calibrated:.4f}m")
        return calibrated

    def _calibrate_ankle_refs(self):
        hp = self.gait_data.hip_period
        orig_qpos = self.data.qpos.copy()
        orig_qvel = self.data.qvel.copy()

        refs = {'r_fwd': np.zeros(hp), 'r_vrt': np.zeros(hp),
                'l_fwd': np.zeros(hp), 'l_vrt': np.zeros(hp)}
        self.ee_ref_3d = np.zeros((hp, 2, 3))

        for i in range(hp):
            angles = self.gait_data.get_joint_angles_at_cycle_idx(i)
            self.data.qpos[:] = self.init_qpos.copy()
            for name, angle in angles.items():
                if name in self._joint_name2qposadr:
                    qi = self._joint_name2qposadr[name]
                    jid = self._joint_name2id.get(name)
                    if jid is not None and self.model.jnt_limited[jid]:
                        angle = np.clip(angle, *self.model.jnt_range[jid])
                    self.data.qpos[qi] = angle
            for name in MONITORED_JOINTS:
                if name in self._joint_name2qposadr:
                    self.data.qpos[self._joint_name2qposadr[name]] = 0.0
            self.data.qpos[2] = self._standing_pelvis_height
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)

            mass = self.model.body_mass[:, None]
            com = (mass * self.data.xipos).sum(0) / mass.sum()
            r = self.data.xpos[self.talus_r_bid].copy()
            l = self.data.xpos[self.talus_l_bid].copy()
            refs['r_fwd'][i] = com[1] - r[1]
            refs['r_vrt'][i] = r[2] - com[2]
            refs['l_fwd'][i] = com[1] - l[1]
            refs['l_vrt'][i] = l[2] - com[2]
            self.ee_ref_3d[i, 0, :] = r - com
            self.ee_ref_3d[i, 1, :] = l - com

        self.data.qpos[:] = orig_qpos
        self.data.qvel[:] = orig_qvel
        mujoco.mj_forward(self.model, self.data)
        print(f"  Ankle refs calibrated ({hp} phases)")
        return refs

    # ══════════════════════════════════════════════════════════
    # Helpers (same as v3)
    # ══════════════════════════════════════════════════════════

    def _get_com(self):
        mass = self.model.body_mass[:, None]
        return (mass * self.data.xipos).sum(0) / mass.sum()

    def _get_height(self):
        return self._get_com()[2]

    def _get_com_velocity(self):
        """COM velocity [-vx, -vy]. Model faces -Y.
        [1]=-vy = forward (positive when walking in -Y direction).
        [0]=-vx = lateral."""
        mass = self.model.body_mass[:, None]
        return ((mass * (-self.data.cvel)).sum(0) / mass.sum())[3:5]

    def _get_angle(self, names):
        return np.array([self.data.qpos[self._joint_name2qposadr[n]] for n in names])

    def _get_feet_heights(self):
        return np.array([self.data.xpos[self.talus_l_bid][2],
                         self.data.xpos[self.talus_r_bid][2]])

    def _get_feet_relative_position(self):
        pelvis = self.data.xpos[self.pelvis_bid]
        return np.array([self.data.xpos[self.talus_l_bid] - pelvis,
                         self.data.xpos[self.talus_r_bid] - pelvis])

    def _get_torso_angle(self):
        return self.data.xquat[self.torso_bid].copy()

    def _get_ankle_sagittal(self):
        com = self._get_com()
        r, l = self.data.xpos[self.talus_r_bid], self.data.xpos[self.talus_l_bid]
        return com[1]-r[1], r[2]-com[2], com[1]-l[1], l[2]-com[2]

    # ══════════════════════════════════════════════════════════
    # Phase helpers (speed-coupled)
    # ══════════════════════════════════════════════════════════

    def _get_gait_phase(self):
        return self.accumulated_phase % 1.0

    def _get_ref_idx(self):
        phase = self._get_gait_phase()
        return int(phase * self.gait_data.hip_period) % self.gait_data.hip_period

    def _advance_phase(self):
        """Fixed time phase (MASS original)."""
        self.accumulated_phase += self.phase_per_step

    # ══════════════════════════════════════════════════════════
    # Motor ratio (for muscle mode)
    # ══════════════════════════════════════════════════════════

    @property
    def motor_ratio(self):
        """Current motor support ratio. 1.0 = full motor, 0.0 = no motor."""
        if self.mode == 'motor':
            return 1.0
        progress = self._global_steps / max(self.decay_steps, 1)
        return max(0.0, 1.0 - progress)

    # ══════════════════════════════════════════════════════════
    # Reward (pure MASS)
    # ══════════════════════════════════════════════════════════

    def _get_ref_rotation_rew(self):
        return np.exp(-np.linalg.norm(5.0 * (self.data.qpos[3:7] - self.target_rot)))

    def _get_joint_angle_rew(self, joint_names):
        angles = self._get_angle(joint_names)
        return np.exp(-5.0 * np.mean(np.abs(angles)))

    def _get_done(self):
        if self._get_height() < self.min_height:
            return 1
        w, x, y, z = self.data.qpos[3:7]
        rx = 1 - 2*(y*y + z*z)
        if np.abs(rx) > self.max_rot:
            return 1
        return 0

    def _compute_reward(self, action):
        w = REWARD_WEIGHTS
        com_vel = self._get_com_velocity()
        fwd_speed, lat_speed = com_vel[1], com_vel[0]  # [1]=-vy=forward, [0]=-vx=lateral
        ref_idx = self._get_ref_idx()

        # ── Pure MASS reward (all 14 joints) ──
        des_angles = []
        for j in ALL_JOINTS:
            if j in self.gait_data.joint_angles_cycle:
                des_angles.append(self.gait_data.joint_angles_cycle[j][ref_idx])
            else:
                des_angles.append(0.0)
        des_angles = np.array(des_angles)
        actual_angles = self._get_angle(ALL_JOINTS)
        p_diff_sq = np.sum(np.square(des_angles - actual_angles))
        r_q = np.exp(-MASS_SIGMA_Q * p_diff_sq)

        com = self._get_com()
        ee_current = np.array([
            self.data.xpos[self.talus_r_bid] - com,
            self.data.xpos[self.talus_l_bid] - com,
        ])
        ee_ref = self.ee_ref_3d[ref_idx]
        ee_diff_sq = np.sum(np.square(ee_current - ee_ref))
        r_ee = np.exp(-MASS_SIGMA_EE * ee_diff_sq)

        mass_reward = r_ee * (MASS_W_Q * r_q + MASS_W_V * 1.0)

        done_flag = self._get_done()

        total = w['mass_reward'] * mass_reward

        info = {
            'mass_reward': mass_reward, 'r_q': r_q, 'r_ee': r_ee,
            'done_flag': done_flag,
            'forward_speed': fwd_speed, 'lateral_speed': lat_speed,
            'height': self._get_height(), 'gait_phase': self._get_gait_phase(),
            'motor_ratio': self.motor_ratio,
            'joint_tracking': r_q,
        }
        return float(total), done_flag, info

    # ══════════════════════════════════════════════════════════
    # Observation (101-dim: base 83 + 4 ankle errors + 14 joint errors)
    # ══════════════════════════════════════════════════════════

    def _get_obs(self):
        ref_idx = self._get_ref_idx()
        r_fwd, r_vrt, l_fwd, l_vrt = self._get_ankle_sagittal()

        ankle_errors = np.array([
            r_fwd - self.ankle_ref['r_fwd'][ref_idx],
            r_vrt - self.ankle_ref['r_vrt'][ref_idx],
            l_fwd - self.ankle_ref['l_fwd'][ref_idx],
            l_vrt - self.ankle_ref['l_vrt'][ref_idx],
        ], dtype=np.float32)

        des_angles = []
        for j in ALL_JOINTS:
            if j in self.gait_data.joint_angles_cycle:
                des_angles.append(self.gait_data.joint_angles_cycle[j][ref_idx])
            else:
                des_angles.append(0.0)
        des_angles = np.array(des_angles, dtype=np.float32)
        actual_angles = self._get_angle(ALL_JOINTS).astype(np.float32)
        joint_errors = actual_angles - des_angles  # 14-dim

        obs_parts = [
            self.data.qpos[2:].copy(),                    # 33
            self.data.qvel[:].copy() * self.dt,            # 34
            self._get_com_velocity(),                      #  2
            self._get_torso_angle(),                       #  4
            self._get_feet_heights(),                      #  2
            np.array([self._get_height()]),                #  1
            self._get_feet_relative_position().flatten(),  #  6
            np.array([self._get_gait_phase()]),            #  1
            ankle_errors,                                  #  4
            joint_errors,                                  # 14
        ]
        return np.concatenate(obs_parts).astype(np.float32)

    # ══════════════════════════════════════════════════════════
    # Step
    # ══════════════════════════════════════════════════════════

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        if self.mode == 'motor':
            # Motor mode: action = 14-dim motor torques, muscles off
            action = np.clip(action, -1.0, 1.0)
            self.data.ctrl[self.muscle_idx] = 0.0
            self.data.ctrl[self.motor_idx] = action
        else:
            # Muscle mode: action = 80-dim muscle activations
            action = np.clip(action, 0.0, 1.0)
            self.data.ctrl[self.muscle_idx] = action

            # Teacher provides decaying motor support
            obs_for_teacher = self._get_obs()
            teacher_action, _ = self.teacher.predict(obs_for_teacher, deterministic=True)
            teacher_action = np.clip(teacher_action, -1.0, 1.0)
            self.data.ctrl[self.motor_idx] = teacher_action * self.motor_ratio

        # Physics
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._advance_phase()
        self._global_steps += 1

        obs = self._get_obs()
        reward, done_flag, info = self._compute_reward(action)
        self.steps += 1

        terminated = done_flag > 0.5
        truncated = (not terminated) and (self.steps >= self.MAX_EPISODE_STEPS)

        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(reward):
            reward = 0.0

        return obs, float(reward), terminated, truncated, info

    # ══════════════════════════════════════════════════════════
    # Reset
    # ══════════════════════════════════════════════════════════

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)
        self.steps = 0

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos.copy()

        # ── DeepMimic-style RSI: always start from random gait phase ──
        random_phase = self.np_random.uniform(0, 1)
        self.accumulated_phase = random_phase
        ref_idx = int(random_phase * self.gait_data.hip_period) % self.gait_data.hip_period

        # ── Set joint angles from C3D at chosen phase ──
        for j in TRACKED_JOINTS:
            if j in self.gait_data.joint_angles_cycle and j in self._joint_name2qposadr:
                angle = self.gait_data.joint_angles_cycle[j][ref_idx]
                qi = self._joint_name2qposadr[j]
                jid = self._joint_name2id.get(j)
                if jid is not None and self.model.jnt_limited[jid]:
                    angle = np.clip(angle, *self.model.jnt_range[jid])
                self.data.qpos[qi] = angle

        # Set monitored joints to neutral
        for name in MONITORED_JOINTS:
            if name in self._joint_name2qposadr:
                self.data.qpos[self._joint_name2qposadr[name]] = 0.0

        self.data.qpos[2] = self._standing_pelvis_height

        # ── Set reference velocities (DeepMimic RSI) ──
        # Root linear velocity: model faces -Y
        self.data.qvel[0] = 0.0
        self.data.qvel[1] = -self.gait_data.c3d_walking_speed  # forward in -Y
        self.data.qvel[2] = 0.0
        self.data.qvel[3:6] = 0.0

        # Joint angular velocities from C3D
        for j in TRACKED_JOINTS:
            if j in self.gait_data.joint_velocities_cycle and j in self._joint_name2dofadr:
                dof_adr = self._joint_name2dofadr[j]
                self.data.qvel[dof_adr] = self.gait_data.joint_velocities_cycle[j][ref_idx]

        # Monitored joints: zero velocity
        for j in MONITORED_JOINTS:
            if j in self._joint_name2dofadr:
                self.data.qvel[self._joint_name2dofadr[j]] = 0.0

        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0)

        return obs, {}

    # ══════════════════════════════════════════════════════════
    # Rendering
    # ══════════════════════════════════════════════════════════

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
