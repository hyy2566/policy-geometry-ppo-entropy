#!/usr/bin/env python3
"""
MyoLeg Torque Walk Environment — V3 Reward
============================================
14-dim torque control with V3 reward function from C3D gait data.

Changes from original torque env:
  - V3 reward: C3D hip refs, ankle trajectory, standing penalty, lateral penalty
  - Initial pose: C3D heel-strike angles + calibrated pelvis height
  - Gait phase: from cycle_duration / env_dt (not fixed hip_period=100)
  - Observation: 83-dim base + 4 ankle errors = 87-dim

Usage:
    from myoleg_torque_env_v3 import MyoLegTorqueV3Env
    env = MyoLegTorqueV3Env(c3d_path='data/02_01.c3d')
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# ── C3D processing (reused from sac_2026_3_23.py) ──────────────

TRACKED_JOINTS = [
    'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r',
    'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l',
]
MONITORED_JOINTS = [
    'hip_adduction_l', 'hip_adduction_r',
    'hip_rotation_l', 'hip_rotation_r',
    'subtalar_angle_r', 'subtalar_angle_l',
    'mtp_angle_r', 'mtp_angle_l',
]
# All joints tracked for r_q (TRACKED: C3D reference, MONITORED: reference=0)
ALL_JOINTS = TRACKED_JOINTS + MONITORED_JOINTS  # 14 joints total
FOOT_BODIES = ['calcn_r', 'calcn_l', 'toes_r', 'toes_l', 'talus_r', 'talus_l']

REWARD_WEIGHTS = {
    'mass_reward':      20.0,   # MASS: r_ee * (0.75*r_q + 0.1), range [0, 0.85] → [0, 17]
}

# MASS reward coefficients (from Environment.cpp)
# σ_q adjusted: 2.0 × 6/14 ≈ 0.857 to maintain per-joint sensitivity with 14 joints
MASS_SIGMA_Q  = 0.857  # joint angle matching (14 joints, was 2.0 for 6 joints)
MASS_SIGMA_EE = 40.0   # end-effector position matching sensitivity
MASS_W_Q      = 0.75   # weight for r_q
MASS_W_V      = 0.1    # weight for r_v (≡1.0 due to v_diff=0 bug)

# Global C3D cache
_GAIT_DATA = None
_GAIT_DATA_PATH = None

def get_gait_data(c3d_path):
    global _GAIT_DATA, _GAIT_DATA_PATH
    if _GAIT_DATA is None or _GAIT_DATA_PATH != c3d_path:
        from scipy.signal import savgol_filter, find_peaks
        import c3d as c3d_lib
        _GAIT_DATA = C3DGaitData(c3d_path)
        _GAIT_DATA_PATH = c3d_path
    return _GAIT_DATA


class C3DGaitData:
    """Extract gait references from C3D. Identical to sac_2026_3_23.py."""

    def __init__(self, filepath):
        import c3d as c3d_lib
        from scipy.signal import savgol_filter, find_peaks

        with open(filepath, 'rb') as f:
            reader = c3d_lib.Reader(f)
            self.fps = reader.point_rate
            self.dt = 1.0 / self.fps
            names = [l.strip().replace('TakeoMonday:', '') for l in reader.point_labels]
            pts = np.array([p[:, :3] for _, p, _ in reader.read_frames()]) / 1000.0
            self.n_frames = pts.shape[0]
            idx = {name: i for i, name in enumerate(names)}

        self.marker_aliases = {
            'RFWT': ['RFWT', 'R.ASIS', 'RASIS'], 'RBWT': ['RBWT', 'R.PSIS', 'RPSIS'],
            'LFWT': ['LFWT', 'L.ASIS', 'LASIS'], 'LBWT': ['LBWT', 'L.PSIS', 'LPSIS'],
            'RKNE': ['RKNE', 'R.Knee', 'RKnee', 'R_Knee'],
            'LKNE': ['LKNE', 'L.Knee', 'LKnee', 'L_Knee'],
            'RANK': ['RANK', 'R.Ankle', 'RAnkle', 'R_Ankle'],
            'LANK': ['LANK', 'L.Ankle', 'LAnkle', 'L_Ankle'],
            'RTOE': ['RTOE', 'R.Toe', 'RToe', 'R_Toe'],
            'LTOE': ['LTOE', 'L.Toe', 'LToe', 'L_Toe'],
            'RHEE': ['RHEE', 'R.Heel', 'RHeel', 'R_Heel'],
            'LHEE': ['LHEE', 'L.Heel', 'LHeel', 'L_Heel'],
        }

        def get_marker(name):
            candidates = self.marker_aliases.get(name, [name])
            for cand in candidates:
                if cand in idx:
                    return pts[:, idx[cand], :]
            raise KeyError(f"Marker '{name}' not found. Available: {list(idx.keys())}")

        rfwt, rbwt = get_marker('RFWT'), get_marker('RBWT')
        lfwt, lbwt = get_marker('LFWT'), get_marker('LBWT')
        self.pelvis_center = (rfwt + rbwt + lfwt + lbwt) / 4.0
        self._detect_axes(self.pelvis_center)

        self.heel_r = get_marker('RHEE')
        self._compute_joint_angles(get_marker, savgol_filter)
        self._detect_gait_cycle(find_peaks, savgol_filter)
        self._resample_to_cycle()

        print(f"[C3D] {filepath}: {self.n_frames} frames, {self.fps} Hz")
        print(f"  Cycle: {self.hip_period} frames, {self.cycle_duration:.4f}s")

    def _detect_axes(self, pelvis):
        ranges = [np.max(pelvis[:, i]) - np.min(pelvis[:, i]) for i in range(3)]
        self.ap_axis = int(np.argmax(ranges))
        self.ap_sign = 1 if pelvis[-1, self.ap_axis] > pelvis[0, self.ap_axis] else -1
        remaining = [i for i in range(3) if i != self.ap_axis]
        self.v_axis = remaining[np.argmax([np.mean(pelvis[:, i]) for i in remaining])]
        self.v_sign = 1

    def _compute_joint_angles(self, get_marker, savgol_filter):
        self.joint_angles = {}
        for s in ['r', 'l']:
            S = s.upper()
            hip = (get_marker(f'{S}FWT') + get_marker(f'{S}BWT')) / 2
            knee, ankle = get_marker(f'{S}KNE'), get_marker(f'{S}ANK')
            toe, heel = get_marker(f'{S}TOE'), get_marker(f'{S}HEE')
            ha, ka, aa = [], [], []
            for i in range(self.n_frames):
                th, sh, ft = knee[i]-hip[i], ankle[i]-knee[i], toe[i]-heel[i]
                th_ap, th_v = th[self.ap_axis]*self.ap_sign, th[self.v_axis]*self.v_sign
                sh_ap, sh_v = sh[self.ap_axis]*self.ap_sign, sh[self.v_axis]*self.v_sign
                ft_ap, ft_v = ft[self.ap_axis]*self.ap_sign, ft[self.v_axis]*self.v_sign
                ha.append(np.arctan2(-th_ap, -th_v))
                th_n = th / (np.linalg.norm(th)+1e-8)
                sh_n = sh / (np.linalg.norm(sh)+1e-8)
                ka.append(np.arccos(np.clip(np.dot(-th_n, sh_n), -1, 1)) - np.pi)
                aa.append(np.arctan2(ft_v, ft_ap) - np.arctan2(sh_ap, -sh_v))
            w = min(11, self.n_frames // 6 * 2 + 1)
            if w >= 5:
                ha = savgol_filter(ha, w, 3)
                ka = savgol_filter(ka, w, 3)
                aa = savgol_filter(aa, w, 3)
            self.joint_angles[f'hip_flexion_{s}'] = -np.array(ha)   # negated to match MuJoCo convention (confirmed via kinematic replay)
            self.joint_angles[f'knee_angle_{s}'] = -np.array(ka)
            self.joint_angles[f'ankle_angle_{s}'] = np.array(aa)

    def _detect_gait_cycle(self, find_peaks, savgol_filter):
        rhee_z = self.heel_r[:, self.v_axis]
        rhee_s = savgol_filter(rhee_z, min(15, self.n_frames//4*2+1), 3)
        peaks, _ = find_peaks(-rhee_s, distance=int(0.5*self.fps), prominence=0.003)
        if len(peaks) >= 2:
            self.cycle_start_frame, self.cycle_end_frame = peaks[0], peaks[1]
        else:
            hip_r = self.joint_angles['hip_flexion_r']
            hc = hip_r - np.mean(hip_r)
            corr = np.correlate(hc, hc, mode='full')[self.n_frames-1:]
            corr /= (corr[0]+1e-12)
            ml, mx = int(0.5*self.fps), min(int(2*self.fps), self.n_frames-1)
            self.cycle_start_frame = 0
            self.cycle_end_frame = np.argmax(corr[ml:mx]) + ml
        cl = self.cycle_end_frame - self.cycle_start_frame
        self.cycle_duration = cl / self.fps
        self.hip_period = cl

    def _resample_to_cycle(self):
        ci = np.arange(self.cycle_start_frame, self.cycle_end_frame)
        self.hip_ref_cycle = {
            'l': self.joint_angles['hip_flexion_l'][ci].copy(),
            'r': self.joint_angles['hip_flexion_r'][ci].copy(),
        }
        self.joint_angles_cycle = {}
        for name, arr in self.joint_angles.items():
            self.joint_angles_cycle[name] = arr[ci].copy()

        # ── Compute walking speed from C3D pelvis displacement ──
        p_start = self.pelvis_center[self.cycle_start_frame]
        p_end = self.pelvis_center[self.cycle_end_frame]
        displacement = np.linalg.norm(p_end - p_start)  # 3D distance
        self.c3d_walking_speed = displacement / self.cycle_duration
        print(f"  C3D walking speed: {self.c3d_walking_speed:.3f} m/s")

        # ── Compute reference joint velocities (for RSI) ──
        # Numerical differentiation of joint angles over the gait cycle
        dt_c3d = 1.0 / self.fps  # C3D timestep (e.g., 1/120 = 0.00833s)
        self.joint_velocities_cycle = {}
        for name, angles in self.joint_angles_cycle.items():
            # Use np.gradient for smooth cyclic differentiation
            # Pad with wrap-around for correct boundary derivatives
            padded = np.concatenate([angles[-2:], angles, angles[:2]])
            vel_padded = np.gradient(padded, dt_c3d)
            self.joint_velocities_cycle[name] = vel_padded[2:-2]  # trim padding

        # ── Compute reference pelvis velocity per phase ──
        # Pelvis trajectory during one cycle
        pelvis_cycle = self.pelvis_center[ci]  # shape (hip_period, 3)
        padded_pelvis = np.vstack([pelvis_cycle[-2:], pelvis_cycle, pelvis_cycle[:2]])
        pelvis_vel_padded = np.gradient(padded_pelvis, dt_c3d, axis=0)
        self.pelvis_velocity_cycle = pelvis_vel_padded[2:-2]  # (hip_period, 3) in m/s
        # Convert C3D mm to m if needed (C3D is already in meters after our processing)

    def get_joint_angles_at_cycle_idx(self, idx):
        idx = idx % self.hip_period
        return {n: self.joint_angles_cycle[n][idx]
                for n in TRACKED_JOINTS if n in self.joint_angles_cycle}


# ═══════════════════════════════════════════════════════════════
# Torque V3 Environment
# ═══════════════════════════════════════════════════════════════

class MyoLegTorqueV3Env(gym.Env):
    """
    MyoLeg 14-dim torque control with V3 C3D-based reward.

    Observation (101-dim):
        qpos_without_xy  (33)  — root z/quat + joint angles
        qvel             (34)  — velocities (scaled by dt)
        com_vel          (2)   — COM velocity [-vx, -vy] (model faces -Y)
        torso_angle      (4)   — torso quaternion
        feet_heights     (2)   — talus z
        height           (1)   — COM z
        feet_rel_pos     (6)   — feet relative to pelvis
        phase_var        (1)   — gait phase [0,1)
        ankle_errors     (4)   — ankle position errors vs C3D ref
        joint_errors     (6)   — joint angle errors vs C3D ref (all 6 tracked)

    Reward (pure MASS):
        mass_reward×20: r_ee * (0.75*r_q + 0.1)
          r_q  = exp(-2.0  × Σ(Δq²))  — 6 joint angle matching
          r_ee = exp(-40.0 × Σ(Δee²)) — 3D EE position (COM-compensated)
        No done penalty (SAC handles V(terminal)=0 automatically)
        No ctrl_cost (matches MASS original)
    """

    metadata = {"render_modes": ["human", "rgb_array"]}
    MAX_EPISODE_STEPS = 1000

    def __init__(
        self,
        xml_path=None,
        c3d_path=None,
        min_height=0.8,
        max_rot=0.8,
        frame_skip=4,
        ctrl_cost_weight=0.1,
        render_mode=None,
    ):
        super().__init__()

        # ── Resolve model path ──
        if xml_path is None:
            xml_path = self._find_model()
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"Model not found: {xml_path}\nRun step1_generate_model.py")

        # ── Resolve C3D path ──
        if c3d_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            for candidate in [
                os.path.join(script_dir, 'data', '02_01.c3d'),
                os.path.join(script_dir, '02_01.c3d'),
            ]:
                if os.path.exists(candidate):
                    c3d_path = candidate
                    break
            if c3d_path is None:
                raise FileNotFoundError("C3D file not found. Pass --c3d or put 02_01.c3d in data/")

        # ── Load MuJoCo model ──
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip

        if self.model.na > 0:
            raise RuntimeError(f"Model has na={self.model.na}. Use torque model.")

        # ── Parameters ──
        self.min_height = min_height
        self.max_rot = max_rot
        self.ctrl_cost_weight = ctrl_cost_weight
        self.steps = 0
        self.accumulated_phase = 0.0  # speed-coupled gait phase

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

        # ── Cache joint mappings ──
        self._joint_name2id = {}
        self._joint_name2qposadr = {}
        self._joint_name2dofadr = {}
        for jid in range(self.model.njnt):
            name = self.model.joint(jid).name
            self._joint_name2id[name] = jid
            self._joint_name2qposadr[name] = self.model.jnt_qposadr[jid]
            self._joint_name2dofadr[name] = self.model.jnt_dofadr[jid]

        # ── Initial state from keyframe (for orientation reference) ──
        self.init_qpos = self.model.key_qpos[0].copy()
        self.target_rot = self.init_qpos[3:7].copy()

        # ── CRITICAL: set valid state before calibration ──
        # MjData(model) initializes qpos to all zeros, including quat [0,0,0,0].
        # Calibration runs FK which needs correct body orientation.
        # Without this, pelvis height and ALL ankle references are wrong.
        self.data.qpos[:] = self.init_qpos
        mujoco.mj_forward(self.model, self.data)

        # ── Load C3D gait data ──
        self.gait_data = get_gait_data(c3d_path)

        # Gait timing: cycle_duration / env_dt = sim steps per cycle
        self.phase_per_step = self.dt / self.gait_data.cycle_duration
        self.sim_hip_period = int(round(
            self.gait_data.cycle_duration / self.dt))

        # ── Target velocity from C3D ──
        self.target_vel = self.gait_data.c3d_walking_speed

        # ── Calibrate pelvis height from C3D pose ──
        self._standing_pelvis_height = self._calibrate_pelvis_height()

        # ── Calibrate ankle references from simulation FK ──
        self.ankle_ref = self._calibrate_ankle_refs()

        # ── Spaces ──
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.model.nu,), dtype=np.float32,
        )

        # Compute obs shape
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos
        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=obs.shape, dtype=np.float32,
        )

        self.render_mode = render_mode
        self._viewer = None

    # ══════════════════════════════════════════════════════════
    # Model path resolution
    # ══════════════════════════════════════════════════════════

    @staticmethod
    def _find_model():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        path_file = os.path.join(script_dir, 'model_path.txt')
        if os.path.exists(path_file):
            with open(path_file) as f:
                return f.read().strip()
        try:
            import myosuite
            return os.path.join(myosuite.__path__[0], 'simhive', 'myo_sim',
                                'leg', 'myolegs_torque.xml')
        except ImportError:
            pass
        raise FileNotFoundError("Cannot find torque model.")

    # ══════════════════════════════════════════════════════════
    # Calibration (from sac_2026_3_23.py)
    # ══════════════════════════════════════════════════════════

    def _calibrate_pelvis_height(self):
        """Set pelvis height so lowest foot is ~5mm above ground at C3D heel-strike pose."""
        orig_qpos = self.data.qpos.copy()
        orig_qvel = self.data.qvel.copy()

        # Set C3D heel-strike angles (phase=0)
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

        self.data.qpos[2] = 1.0  # temporary height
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
        """Record ankle-to-COM distances at each gait phase using simulation FK.
        Stores 2D (for obs) and full 3D (for MASS ee_diff)."""
        hp = self.gait_data.hip_period
        orig_qpos = self.data.qpos.copy()
        orig_qvel = self.data.qvel.copy()

        refs = {'r_fwd': np.zeros(hp), 'r_vrt': np.zeros(hp),
                'l_fwd': np.zeros(hp), 'l_vrt': np.zeros(hp)}
        # Full 3D: (hp, 2_EEs, 3_xyz) — EE position relative to COM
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

            com = self._get_com()
            r_pos = self.data.xpos[self.talus_r_bid].copy()
            l_pos = self.data.xpos[self.talus_l_bid].copy()

            # 2D refs (for obs ankle_errors)
            refs['r_fwd'][i] = com[1] - r_pos[1]
            refs['r_vrt'][i] = r_pos[2] - com[2]
            refs['l_fwd'][i] = com[1] - l_pos[1]
            refs['l_vrt'][i] = l_pos[2] - com[2]

            # 3D refs (MASS ee_diff: EE relative to COM, removes root translation)
            self.ee_ref_3d[i, 0, :] = r_pos - com
            self.ee_ref_3d[i, 1, :] = l_pos - com

        self.data.qpos[:] = orig_qpos
        self.data.qvel[:] = orig_qvel
        mujoco.mj_forward(self.model, self.data)

        print(f"  Ankle refs calibrated ({hp} phases, 2D+3D)")
        return refs

    # ══════════════════════════════════════════════════════════
    # Physics helpers
    # ══════════════════════════════════════════════════════════

    def _get_com(self):
        mass = self.model.body_mass[:, None]
        return (mass * self.data.xipos).sum(0) / mass.sum()

    def _get_height(self):
        return self._get_com()[2]

    def _get_com_velocity(self):
        """COM velocity [-vx, -vy]. Model faces -Y direction.
        com_vel[0] = -vx (lateral, positive = moving in -x = right side)
        com_vel[1] = -vy (forward, positive = moving in -y = forward)
        """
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
        """Gait phase [0, 1), advances proportionally to actual speed."""
        return self.accumulated_phase % 1.0

    def _get_ref_idx(self):
        phase = self._get_gait_phase()
        return int(phase * self.gait_data.hip_period) % self.gait_data.hip_period

    def _advance_phase(self):
        """
        Fixed time phase (MASS original).
        Phase advances at constant rate regardless of speed.
        Standing still → phase keeps advancing → reference mismatches → reward drops to 0.
        """
        self.accumulated_phase += self.phase_per_step

    # ══════════════════════════════════════════════════════════
    # MASS Reward (adapted from Environment.cpp:341-396)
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

    def _compute_mass_reward(self, ref_idx):
        """
        MASS reward: r = r_ee * (w_q * r_q + w_v * r_v)

        r_q:  exp(-σ_q  * ||p_diff||²)  — joint angle matching (all 14 joints)
              TRACKED_JOINTS: reference from C3D
              MONITORED_JOINTS: reference = 0 (neutral)
        r_ee: exp(-σ_ee * ||ee_diff||²)  — end-effector position matching (COM-compensated 3D)
        r_v:  1.0 (v_diff=0 bug in original MASS, kept for fidelity)
        """
        # ── r_q: joint angle matching (all 14 joints) ──
        des_angles = []
        for j in ALL_JOINTS:
            if j in self.gait_data.joint_angles_cycle:
                des_angles.append(self.gait_data.joint_angles_cycle[j][ref_idx])
            else:
                des_angles.append(0.0)  # MONITORED: reference = 0
        des_angles = np.array(des_angles)
        actual_angles = self._get_angle(ALL_JOINTS)
        p_diff_sq = np.sum(np.square(des_angles - actual_angles))
        r_q = np.exp(-MASS_SIGMA_Q * p_diff_sq)

        # ── r_ee: end-effector position matching (COM-compensated) ──
        com = self._get_com()
        ee_current = np.array([
            self.data.xpos[self.talus_r_bid] - com,
            self.data.xpos[self.talus_l_bid] - com,
        ])
        ee_ref = self.ee_ref_3d[ref_idx]
        ee_diff = ee_current - ee_ref
        ee_diff_sq = np.sum(np.square(ee_diff))
        r_ee = np.exp(-MASS_SIGMA_EE * ee_diff_sq)

        # ── r_v: velocity matching (≡ 1.0, original MASS bug) ──
        r_v = 1.0

        # ── Combined MASS reward ──
        r_mass = r_ee * (MASS_W_Q * r_q + MASS_W_V * r_v)

        return r_mass, r_q, r_ee, r_v, des_angles, actual_angles

    def _compute_reward(self, action):
        w = REWARD_WEIGHTS
        com_vel = self._get_com_velocity()
        fwd_speed, lat_speed = com_vel[1], com_vel[0]  # [1]=-vy=forward, [0]=-vx=lateral
        ref_idx = self._get_ref_idx()

        # ── Pure MASS imitation reward (no extra terms) ──
        mass_reward, r_q, r_ee, r_v, des_angles, actual_angles = \
            self._compute_mass_reward(ref_idx)

        done_flag = self._get_done()

        total = w['mass_reward'] * mass_reward

        # Per-joint errors for debugging
        joint_errors = {ALL_JOINTS[i]: float(np.degrees(abs(des_angles[i] - actual_angles[i])))
                        for i in range(len(ALL_JOINTS))}

        info = {
            'mass_reward': mass_reward, 'r_q': r_q, 'r_ee': r_ee,
            'done_flag': done_flag,
            'forward_speed': fwd_speed, 'lateral_speed': lat_speed,
            'height': self._get_height(), 'gait_phase': self._get_gait_phase(),
            'joint_errors': joint_errors,
            'joint_tracking': r_q,
        }
        return float(total), done_flag, info

    # ══════════════════════════════════════════════════════════
    # Observation (base 83 + 4 ankle errors + 14 joint errors = 101-dim)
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

        # Joint angle errors: (actual - reference) for all 14 joints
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
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.data.ctrl[:] = action

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # Advance gait phase based on actual speed BEFORE computing obs/reward.
        self._advance_phase()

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
    # Reset — C3D heel-strike initial pose
    # ══════════════════════════════════════════════════════════

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)
        self.steps = 0

        mujoco.mj_resetData(self.model, self.data)

        # Start from keyframe 0 (get correct orientation)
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

        # Set monitored joints to neutral (reference = 0)
        for name in MONITORED_JOINTS:
            if name in self._joint_name2qposadr:
                self.data.qpos[self._joint_name2qposadr[name]] = 0.0

        # Set calibrated pelvis height
        self.data.qpos[2] = self._standing_pelvis_height

        # ── Set reference velocities (DeepMimic RSI) ──
        # Root linear velocity: model faces -Y, so forward = -Y
        self.data.qvel[0] = 0.0                              # vx (lateral) = 0
        self.data.qvel[1] = -self.gait_data.c3d_walking_speed  # vy (forward in -Y)
        self.data.qvel[2] = 0.0                              # vz (vertical) ≈ 0
        # Root angular velocity = 0 (straight walking, no rotation)
        self.data.qvel[3:6] = 0.0

        # Joint angular velocities from C3D numerical differentiation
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

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


# ═══════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 60)
    print("MyoLeg Torque V3 Environment — Self Test")
    print("=" * 60)

    env = MyoLegTorqueV3Env()
    obs, info = env.reset(seed=42)

    print(f"\nEnvironment:")
    print(f"  obs_dim  = {env.observation_space.shape[0]}")
    print(f"  act_dim  = {env.action_space.shape[0]}")
    print(f"  dt       = {env.dt:.4f}s")
    print(f"  phase/step = {env.phase_per_step:.6f}")
    print(f"  sim_hip_period = {env.sim_hip_period}")

    print(f"\nInitial state:")
    print(f"  COM height  = {env._get_height():.4f}m")
    print(f"  done_flag   = {env._get_done()}")
    print(f"  ref_rot     = {env._get_ref_rotation_rew():.4f}")

    total_reward = 0
    for i in range(200):
        action = env.action_space.sample() * 0.05
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        if (i+1) % 50 == 0:
            print(f"\n  Step {i+1}: h={info['height']:.3f}m, "
                  f"fwd={info['forward_speed']:.3f}m/s, r={reward:.2f}")
        if term:
            print(f"\n  Terminated at step {i+1}")
            break

    print(f"\nTotal reward: {total_reward:.2f}")
    env.close()
    print("Done.")
