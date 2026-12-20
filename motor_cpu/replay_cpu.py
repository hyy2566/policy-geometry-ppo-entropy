"""Replay the Table 1 motor policies on CPU and count both margins on each rollout."""
from pathlib import Path
import argparse, hashlib, json, sys

def load(p):
    return p.read_text(encoding='utf-8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable reproducibility checks.')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo',type=Path,required=True,help='Project directory containing original/ and checkpoints.json')
    cli.add_argument('--weights',type=Path,required=True,help='Directory containing the extracted MyoLeg_controls.zip checkpoint directories')
    cli.add_argument('--c3d',type=Path,required=True,help='CMU 02_01.c3d')
    cli.add_argument('--xml',type=Path,required=True,help='MyoLeg hybrid XML with its model assets')
    cli.add_argument('--out',type=Path,required=True,help='A new directory for the three CPU records')
    opts=cli.parse_args()
    lib=opts.repo.resolve()/'original'
    if opts.out.exists():
        raise FileExistsError('Use a new output directory to preserve earlier results.')
    manifest=json.loads(load(opts.repo/'checkpoints.json'))['MyoLeg_controls.zip']['members']
    canonical=json.loads(load(lib/'verify_table1_CANONICAL_FINAL.json'))['motor']['per_seed']
    trace=json.loads(load(lib/'fig_traces.json'))
    sys.path.insert(0,str(lib))
    import numpy as np
    import torch, stable_baselines3, mujoco, gymnasium
    from stable_baselines3 import PPO
    from myoleg_hybrid_env import MyoLegHybridEnv
    import myoleg_eval_core as core
    opts.out.mkdir(parents=True)
    env_info={'torch':str(torch.__version__),'stable_baselines3':stable_baselines3.__version__,'mujoco':mujoco.__version__,'numpy':np.__version__,'gymnasium':gymnasium.__version__,'python':sys.version.split()[0]}
    files={f:sha(lib/f) for f in ('myoleg_eval_core.py','myoleg_hybrid_env.py','myoleg_torque_env_v3.py','verify_table1_CANONICAL_FINAL.json','fig_traces.json')}
    files.update({'02_01.c3d':sha(opts.c3d),'myolegs_hybrid.xml':sha(opts.xml)})
    for i,ref in enumerate(canonical):
        checkpoint=ref['metadata']['checkpoint'].replace('\\','/').removeprefix('./')
        path=opts.weights/checkpoint
        if sha(path)!=manifest[checkpoint]:
            raise ValueError('Unexpected checkpoint digest for '+checkpoint)
        env=MyoLegHybridEnv(mode='motor',xml_path=str(opts.xml),c3d_path=str(opts.c3d))
        try:
            m=PPO.load(str(path),env=None,device='cpu')
            m.policy.set_training_mode(False)
            assert m.num_timesteps==78000000 and m.device.type=='cpu'
            assert core.file_hash()==ref['metadata']['eval_core_sha256_12']
            r=core.run_episodes(m,env,'sample',protocol='canonical',n_episodes=30,collect_actions=True,verbose=True)
        finally:
            env.close()
        A=r.pop('_trajectories')
        assert len(A)==30 and r['lengths']==ref['sample']['lengths']
        assert np.allclose(r['returns'],ref['sample']['returns'],rtol=0,atol=1e-9)
        assert abs(r['saturation_pct']-ref['sat_stoch'])<1e-12
        assert all(x.shape==(n,14) and np.isfinite(x).all() and np.max(np.abs(x))<=1 for n,x in zip(r['lengths'],A))
        rows=[{'episode_seed':n,'steps':len(x),'return':ret,'n_components':int(x.size),
               'hits_090':int((np.abs(x)>=0.90).sum()),'hits_095':int((np.abs(x)>=0.95).sum())}
              for n,(ret,x) in enumerate(zip(r['returns'],A))]
        vals=np.ascontiguousarray(np.concatenate(A),dtype='<f8')
        doc={'seed':i,'checkpoint':checkpoint,'checkpoint_sha256':sha(path),'steps':int(m.num_timesteps),
             'device':'cpu','execution':'stochastic','protocol':'canonical','packages':env_info,
             'inputs_sha256':files,'actions_sha256':hashlib.sha256(vals.tobytes()).hexdigest(),
             'n_components':int(vals.size),'pct_ge_090':float(100*(np.abs(vals)>=.90).mean()),
             'pct_ge_095':float(100*(np.abs(vals)>=.95).mean()),'episodes':rows}
        if i==0:
            assert trace['meta']['episode_seed']==0 and trace['motor']['checkpoint'].replace('\\','/')==checkpoint
            assert np.array_equal(A[0][:300],np.asarray(trace['motor']['actions'])[:300])
            doc['figure_2A_motor_300_steps_matched']=True
            doc['trace_hits_090']=int((np.abs(A[0][:300])>=.90).sum())
            doc['trace_components']=int(A[0][:300].size)
        out=opts.out/f'motor_cpu_s{i}.json'
        out.write_bytes((json.dumps(doc,indent=2)+'\n').encode())
        print('CPU matched',i,doc['n_components'],doc['pct_ge_090'],doc['pct_ge_095'],doc['actions_sha256'],flush=True)

if __name__=='__main__':
    main()
