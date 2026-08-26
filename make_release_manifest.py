#!/usr/bin/env python3
"""
make_release_manifest.py
========================
Produces one JSON file containing everything the paper's Reproducibility Notes
list as a release blocker, plus the provenance needed to check that the archive
is complete.

The four blockers, in the order the paper states them:

    (i)   environment lockfile and system manifest from the machine that
          produced the checkpoints
    (ii)  resolved Stable-Baselines3 field values that the MyoLeg training
          source does not override, read back from a checkpoint rather than
          assumed
    (iii) the model.opt.timestep of the generated MyoLeg XML together with the
          environment frame skip, so a MyoLeg control frequency can be quoted
    (iv)  the anonymized or public repository URL

RUN THIS FROM THE ORIGINAL TRAINING ENVIRONMENT. A reconstructed environment
answers a different question: the manifest is supposed to describe the machine
that produced the checkpoints, not one that can load them.

Design rules
------------
**Nothing is guessed.** Every field that cannot be determined is written as
``null`` together with a sibling ``*_status`` string explaining why, so that a
missing value is visibly missing rather than silently plausible. A library
default is never substituted for a value that was not recorded.

**Failures are captured, not raised.** A missing MuJoCo model or an
unimportable module must not prevent the rest of the manifest from being
written, because the parts that do succeed are still needed. Every probe
records its own exception text.

**The output is the audit.** The final ``blockers`` block states, per blocker,
whether it is now satisfied. A blocker is satisfied only when the value is
actually present, not when the probe merely ran.

Usage
-----
    python make_release_manifest.py --repo-url https://anonymous.4open.science/r/XXXX

    python make_release_manifest.py ^
        --repo-url https://github.com/<user>/<repo> ^
        --sb3-checkpoint checkpoints_muscle_tanhenv_seed0\\muscle_tanhenv_seed0_final.zip ^
        --sb3-checkpoint checkpoints_tanh_noent_seed0_cont\\muscle_tanhenv_seed0_final.zip ^
        --sb3-checkpoint checkpoints_muscle_tanhHa_seed0_cont\\muscle_tanhHa_seed0_final.zip ^
        --dog-checkpoint dog_runs_final3m\\dog_latent_c0.001_s0_3000320_final.pt ^
        --myoleg-xml generated_hybrid.xml ^
        --out release_manifest.json

If ``--myoleg-xml`` is omitted the script builds the MyoLeg environment itself
and reads the timestep from the live model, which is the more reliable route
because it also captures the frame skip actually used at training time.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback

SCHEMA_VERSION = "release-manifest-v1"

# Fields Stable-Baselines3 resolves internally. The MyoLeg training source does
# not override several of these, which is exactly why they must be read back
# from a checkpoint instead of being copied out of a library's documentation.
SB3_FIELDS = [
    "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
    "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef",
    "max_grad_norm", "use_sde", "sde_sample_freq", "target_kl", "seed",
    "num_timesteps", "_n_updates", "learning_rate", "device", "n_envs",
]

# Every package whose version the paper needs. `import_name` differs from the
# distribution name for several of these.
PACKAGES = [
    ("python", None), ("torch", "torch"), ("numpy", "numpy"),
    ("gymnasium", "gymnasium"), ("gym", "gym"),
    ("stable_baselines3", "stable_baselines3"), ("mujoco", "mujoco"),
    ("myosuite", "myosuite"), ("dm_control", "dm_control"),
    ("shimmy", "shimmy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"),
    ("cloudpickle", "cloudpickle"), ("ezc3d", "ezc3d"),
]


# ── helpers ─────────────────────────────────────────────────────────────────
def probe(fn, *a, **kw):
    """Run a probe and capture its failure instead of propagating it.

    Returns (value, status). `status` is 'ok' or the exception text. A manifest
    that stops at the first missing dependency is useless, because the missing
    dependency is often the thing being documented.
    """
    try:
        return fn(*a, **kw), "ok"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    """Capture a shell command's output, or the reason it could not run."""
    exe = cmd[0]
    if shutil.which(exe) is None:
        return {"command": cmd, "status": f"{exe} not on PATH", "stdout": None}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return {"command": cmd, "status": "ok" if r.returncode == 0
                else f"exit {r.returncode}",
                "stdout": r.stdout, "stderr": r.stderr or None}
    except Exception as exc:
        return {"command": cmd, "status": f"{type(exc).__name__}: {exc}",
                "stdout": None}


def serialise(v, depth=0):
    """JSON-safe rendering that keeps schedules interpretable.

    Stable-Baselines3 stores `learning_rate` and `clip_range` as callables. The
    repr alone does not say whether a schedule is constant, so the callable is
    sampled at three points; for a constant schedule all three agree, and for a
    linear one they do not.
    """
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if depth > 6:
        return repr(v)
    if isinstance(v, (list, tuple, set)):
        return [serialise(x, depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): serialise(x, depth + 1) for k, x in v.items()}
    if callable(v):
        out = {"callable_repr": repr(v)}
        for p in (1.0, 0.5, 0.0):
            try:
                out[f"value_at_progress_{p:g}"] = serialise(v(p), depth + 1)
            except Exception as exc:
                out[f"value_at_progress_{p:g}"] = f"error: {exc}"
        vals = [out.get(f"value_at_progress_{p:g}") for p in (1.0, 0.5, 0.0)]
        if all(isinstance(x, (int, float)) for x in vals):
            out["schedule"] = "constant" if len(set(vals)) == 1 else "non-constant"
        return out
    for attr in ("tolist", "item"):
        if hasattr(v, attr):
            try:
                return serialise(getattr(v, attr)(), depth + 1)
            except Exception:
                pass
    return repr(v)


# ── blocker (i): environment and system ─────────────────────────────────────
def collect_environment():
    env = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(), "release": platform.release(),
            "version": platform.version(), "machine": platform.machine(),
            "processor": platform.processor(), "node_hash":
                hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        },
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "cwd": os.getcwd(),
    }

    pkgs = {}
    for name, mod in PACKAGES:
        if mod is None:
            continue
        try:
            m = importlib.import_module(mod)
            pkgs[name] = {"version": getattr(m, "__version__", "no __version__"),
                          "file": getattr(m, "__file__", None), "status": "ok"}
        except Exception as exc:
            pkgs[name] = {"version": None,
                          "status": f"{type(exc).__name__}: {exc}"}
    env["packages"] = pkgs

    def torch_info():
        import torch
        d = {"version": torch.__version__,
             "cuda_available": torch.cuda.is_available(),
             "cuda_version": torch.version.cuda,
             "cudnn_version": torch.backends.cudnn.version(),
             "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0}
        if torch.cuda.is_available():
            d["devices"] = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                d["devices"].append({
                    "index": i, "name": p.name,
                    "total_memory_bytes": p.total_memory,
                    "capability": f"{p.major}.{p.minor}",
                    "multi_processor_count": p.multi_processor_count})
        return d

    env["torch_runtime"], env["torch_runtime_status"] = probe(torch_info)
    env["pip_freeze"] = run([sys.executable, "-m", "pip", "freeze"])
    env["conda_list"] = run(["conda", "list", "--export"])
    env["nvidia_smi"] = run(["nvidia-smi"])
    env["cpu_count"] = os.cpu_count()
    return env


# ── blocker (ii): resolved SB3 fields ───────────────────────────────────────
def collect_sb3(path, import_modules):
    """Read a MyoLeg checkpoint's resolved hyperparameters.

    Custom policy or distribution classes must be importable before
    `PPO.load`, otherwise unpickling fails. The H(a) trainer defines such a
    class, so `--import-module step2_train_muscle_tanh_Ha` is required for
    those checkpoints. Import failures are recorded rather than raised.
    """
    rec = {"path": path, "exists": os.path.exists(path)}
    if not rec["exists"]:
        rec["status"] = "file not found"
        return rec
    rec["sha256"] = sha256_of(path)
    rec["sha256_12"] = rec["sha256"][:12]
    rec["size_bytes"] = os.path.getsize(path)
    rec["mtime_utc"] = datetime.datetime.fromtimestamp(
        os.path.getmtime(path), datetime.timezone.utc).isoformat()

    rec["import_attempts"] = {}
    for m in import_modules:
        try:
            importlib.import_module(m)
            rec["import_attempts"][m] = "ok"
        except Exception as exc:
            rec["import_attempts"][m] = f"{type(exc).__name__}: {exc}"

    def load():
        from stable_baselines3 import PPO
        model = PPO.load(path, device="cpu", print_system_info=False)
        out = {"resolved": {}, "not_recorded": []}
        for f in SB3_FIELDS:
            if hasattr(model, f):
                out["resolved"][f] = serialise(getattr(model, f))
            else:
                out["not_recorded"].append(f)

        pol = model.policy
        out["policy_class"] = type(pol).__name__
        out["action_dist_class"] = type(getattr(pol, "action_dist", None)).__name__
        out["observation_space"] = str(model.observation_space)
        out["action_space"] = str(model.action_space)
        try:
            out["log_std_shape"] = list(pol.log_std.shape)
            out["log_std_mean"] = float(pol.log_std.detach().mean())
            out["log_std_is_parameter"] = bool(pol.log_std.requires_grad)
        except Exception as exc:
            out["log_std_status"] = f"{type(exc).__name__}: {exc}"
        try:
            out["net_arch"] = serialise(pol.net_arch)
            out["activation_fn"] = getattr(pol, "activation_fn", None).__name__
            out["ortho_init"] = getattr(pol, "ortho_init", None)
        except Exception:
            pass
        try:
            out["optimizer_class"] = type(pol.optimizer).__name__
            out["optimizer_defaults"] = serialise(pol.optimizer.defaults)
        except Exception as exc:
            out["optimizer_status"] = f"{type(exc).__name__}: {exc}"
        return out

    payload, status = probe(load)
    rec["status"] = status
    if payload:
        rec.update(payload)
    else:
        rec["traceback"] = traceback.format_exc()
    return rec


# ── blocker (ii, Dog side): CleanRL checkpoint ──────────────────────────────
def collect_dog(path):
    """Dog checkpoints store their own args, so nothing has to be inferred."""
    rec = {"path": path, "exists": os.path.exists(path)}
    if not rec["exists"]:
        rec["status"] = "file not found"
        return rec
    rec["sha256"] = sha256_of(path)
    rec["sha256_12"] = rec["sha256"][:12]
    rec["size_bytes"] = os.path.getsize(path)

    def load():
        import torch
        blob = torch.load(path, map_location="cpu", weights_only=False)
        out = {"protocol": blob.get("protocol"),
               "global_step": blob.get("global_step"),
               "args": serialise(blob.get("args", {})),
               "top_level_keys": sorted(blob.keys())}
        nrm = blob.get("normalizer") or {}
        out["normalizer_keys"] = sorted(nrm.keys())
        for k, v in nrm.items():
            if isinstance(v, dict) and "count" in v:
                out.setdefault("normalizer_counts", {})[k] = v["count"]
        out["has_optimizer_state"] = "optimizer" in blob
        out["has_rng_state"] = "rng" in blob
        # Stated so a reader does not assume more than the file supports.
        out["resumability"] = ("evaluation-complete: weights, optimizer, "
                               "normaliser statistics and python/numpy/torch-CPU "
                               "RNG are stored; CUDA RNG and simulator state are "
                               "not, so this is not a bitwise-resumable state")
        return out

    payload, status = probe(load)
    rec["status"] = status
    if payload:
        rec.update(payload)
    return rec


# ── blocker (iii): MyoLeg timestep and control frequency ────────────────────
def collect_timestep(xml_path, env_module, env_class, c3d):
    """Determine the MyoLeg control frequency, or say why it cannot be.

    Two routes. Building the live environment is preferred because it also
    yields the frame skip actually used at training time; reading the XML alone
    gives the physics timestep but not the control period. The paper quotes no
    MyoLeg frequency until BOTH numbers are present.
    """
    rec = {"physics_timestep_s": None, "frame_skip": None,
           "control_period_s": None, "control_frequency_hz": None,
           "routes": {}}

    if xml_path:
        def from_xml():
            import mujoco
            m = mujoco.MjModel.from_xml_path(xml_path)
            return {"xml_path": xml_path, "xml_sha256_12": sha256_of(xml_path)[:12],
                    "timestep": float(m.opt.timestep), "nu": int(m.nu),
                    "nq": int(m.nq), "nv": int(m.nv),
                    "integrator": int(m.opt.integrator)}
        val, st = probe(from_xml)
        rec["routes"]["xml"] = {"status": st, "result": val}
        if val:
            rec["physics_timestep_s"] = val["timestep"]

    def from_env():
        mod = importlib.import_module(env_module)
        cls = getattr(mod, env_class)
        try:
            env = cls(c3d_path=c3d)
        except TypeError:
            env = cls()
        out = {"env_class": f"{env_module}.{env_class}"}
        model = None
        for chain in (("sim", "model"), ("unwrapped", "sim", "model"),
                      ("model",), ("env", "sim", "model")):
            o = env
            try:
                for a in chain:
                    o = getattr(o, a)
                model = o
                out["model_attr_path"] = ".".join(chain)
                break
            except AttributeError:
                continue
        if model is not None:
            for attr in ("opt",):
                if hasattr(model, attr):
                    out["physics_timestep_s"] = float(model.opt.timestep)
        for name in ("frame_skip", "n_frames", "_frame_skip", "skip"):
            o = env
            for a in ("", "unwrapped", "env"):
                tgt = o if a == "" else getattr(o, a, None)
                if tgt is not None and hasattr(tgt, name):
                    out["frame_skip"] = int(getattr(tgt, name))
                    out["frame_skip_attr"] = f"{a + '.' if a else ''}{name}"
                    break
            if "frame_skip" in out:
                break
        try:
            out["action_space"] = str(env.action_space)
            out["observation_space"] = str(env.observation_space)
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass
        return out

    val, st = probe(from_env)
    rec["routes"]["live_env"] = {"status": st, "result": val}
    if val:
        rec["physics_timestep_s"] = val.get("physics_timestep_s",
                                            rec["physics_timestep_s"])
        rec["frame_skip"] = val.get("frame_skip")

    ts, fs = rec["physics_timestep_s"], rec["frame_skip"]
    if ts and fs:
        rec["control_period_s"] = ts * fs
        rec["control_frequency_hz"] = 1.0 / (ts * fs)
        rec["status"] = "resolved"
    elif ts and not fs:
        rec["status"] = ("physics timestep found but frame skip not resolved; "
                         "a control frequency MUST NOT be quoted from the "
                         "timestep alone")
    else:
        rec["status"] = ("unresolved; no MyoLeg control frequency may be "
                         "quoted in the manuscript")
    rec["paper_note"] = ("Until control_frequency_hz is non-null, the "
                         "manuscript must not state a MyoLeg switching "
                         "frequency in hertz. The Dog-Stand control period is "
                         "fixed by dm_control at 0.015 s (66.67 Hz) and is "
                         "independent of this probe.")
    return rec


# ── result artefact inventory ───────────────────────────────────────────────
def collect_artifacts(patterns):
    inv = {}
    for pat in patterns:
        files = sorted(glob.glob(pat))
        inv[pat] = {
            "n_matched": len(files),
            "files": [{"path": f, "size_bytes": os.path.getsize(f),
                       "sha256_12": sha256_of(f)[:12]} for f in files[:400]],
        }
        if len(files) > 400:
            inv[pat]["truncated_at"] = 400
    return inv


# ── main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument("--repo-url", default=None,
                    help="blocker (iv): anonymized or public repository URL")
    ap.add_argument("--sb3-checkpoint", action="append", default=[],
                    help="repeatable; MyoLeg .zip checkpoints")
    ap.add_argument("--dog-checkpoint", action="append", default=[],
                    help="repeatable; Dog .pt checkpoints")
    ap.add_argument("--import-module", action="append",
                    default=["step2_train_muscle_tanh_env",
                             "step2_train_muscle_tanh_Ha"],
                    help="modules to import before PPO.load, for custom classes")
    ap.add_argument("--myoleg-xml", default=None)
    ap.add_argument("--env-module", default="myoleg_hybrid_env")
    ap.add_argument("--env-class", default="MyoLegHybridEnv")
    ap.add_argument("--c3d", default="02_01.c3d")
    ap.add_argument("--artifact-glob", action="append",
                    default=["*.json", "*.log", "dog_runs_final3m/*_meta.json"])
    ap.add_argument("--skip-env", action="store_true",
                    help="skip the slow environment probes")
    ap.add_argument("--out", default="release_manifest.json")
    args = ap.parse_args()

    man = {"schema": SCHEMA_VERSION,
           "purpose": ("Satisfies the four release blockers listed in the "
                       "paper's Reproducibility Notes. Fields that could not "
                       "be determined are null with a sibling status string; "
                       "no library default is ever substituted."),
           "invocation": {"argv": sys.argv, "cwd": os.getcwd()}}

    print("  [1/5] environment and system ...", flush=True)
    man["environment"] = {"skipped": True} if args.skip_env else collect_environment()

    print("  [2/5] Stable-Baselines3 checkpoints ...", flush=True)
    man["sb3_checkpoints"] = [collect_sb3(p, args.import_module)
                              for p in args.sb3_checkpoint]

    print("  [3/5] Dog checkpoints ...", flush=True)
    man["dog_checkpoints"] = [collect_dog(p) for p in args.dog_checkpoint]

    print("  [4/5] MyoLeg timestep ...", flush=True)
    man["myoleg_timing"] = collect_timestep(args.myoleg_xml, args.env_module,
                                            args.env_class, args.c3d)

    print("  [5/5] result artefacts ...", flush=True)
    man["artifacts"] = collect_artifacts(args.artifact_glob)

    man["repository"] = {
        "url": args.repo_url,
        "status": "provided" if args.repo_url else
                  "MISSING: pass --repo-url with the anonymized or public URL",
    }

    # ---- the audit: a blocker is satisfied only when a value is present ----
    envp = man["environment"]
    has_versions = (not envp.get("skipped")
                    and any(v.get("version") for v in envp.get("packages", {}).values()))
    has_freeze = (not envp.get("skipped")
                  and (envp.get("pip_freeze", {}) or {}).get("status") == "ok")
    sb3_ok = [c for c in man["sb3_checkpoints"] if c.get("status") == "ok"]
    ts_ok = man["myoleg_timing"].get("control_frequency_hz") is not None

    man["blockers"] = {
        "i_environment_lockfile_and_system_manifest": {
            "satisfied": bool(has_versions and has_freeze),
            "detail": ("package versions and pip freeze captured"
                       if has_versions and has_freeze else
                       "run without --skip-env in the original training "
                       "environment; check environment.pip_freeze.status"),
        },
        "ii_resolved_sb3_fields": {
            "satisfied": bool(sb3_ok),
            "n_checkpoints_read": len(sb3_ok),
            "n_requested": len(args.sb3_checkpoint),
            "detail": ("read from checkpoints" if sb3_ok else
                       "pass --sb3-checkpoint for at least one checkpoint per "
                       "entropy condition; H(a) also needs --import-module "
                       "step2_train_muscle_tanh_Ha"),
        },
        "iii_myoleg_timestep_and_frame_skip": {
            "satisfied": bool(ts_ok),
            "control_frequency_hz": man["myoleg_timing"].get("control_frequency_hz"),
            "detail": man["myoleg_timing"].get("status"),
        },
        "iv_repository_url": {
            "satisfied": bool(args.repo_url),
            "detail": man["repository"]["status"],
        },
    }
    man["all_blockers_satisfied"] = all(
        b["satisfied"] for b in man["blockers"].values())

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, sort_keys=False, ensure_ascii=False)

    print(f"\n  wrote {args.out}\n")
    for k, b in man["blockers"].items():
        print(f"  [{'x' if b['satisfied'] else ' '}] {k}")
        if not b["satisfied"]:
            print(f"        -> {b['detail']}")
    print(f"\n  all blockers satisfied: {man['all_blockers_satisfied']}")
    if not man["all_blockers_satisfied"]:
        print("  The manuscript is not release-ready until every box is ticked.")
        sys.exit(1)


if __name__ == "__main__":
    main()
