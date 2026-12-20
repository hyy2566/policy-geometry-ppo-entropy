"""Recalculate near-boundary occupancy from per-episode counts. No simulator required."""
from pathlib import Path
from statistics import mean,stdev
import hashlib,json,argparse
base=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(records,repo=None):
    if not __debug__:
        raise RuntimeError('Run without -O to enable reproducibility checks.')
    rows=[load(records/f'motor_cpu_s{i}.json') for i in range(3)]
    col90=[];col95=[]
    if repo:
        frozen=repo/'original'
        t1=load(frozen/'verify_table1_CANONICAL_FINAL.json')['motor']['per_seed']
        index=load(repo/'checkpoints.json')['MyoLeg_controls.zip']['members']
        tr=load(frozen/'fig_traces.json')
        assert tr['meta']['episode_seed']==0
        assert sum(abs(a)>=.90 for step in tr['motor']['actions'][:300] for a in step)==433
    for i,r in enumerate(rows):
        assert r['seed']==i and r['device']=='cpu' and r['steps']==78000000
        assert r['protocol']=='canonical' and r['execution']=='stochastic'
        ep=r['episodes']
        assert [x['episode_seed']for x in ep]==list(range(30))
        assert all(0<=x['hits_095']<=x['hits_090']<=x['n_components']==14*x['steps']<=14000 for x in ep)
        n=sum(x['n_components']for x in ep)
        assert n==r['n_components']
        for margin,C in [('090',col90),('095',col95)]:
            C.append(100*sum(x['hits_'+margin]for x in ep)/n)
            assert abs(C[-1]-r['pct_ge_'+margin])<1e-12
        if repo:
            record=t1[i]
            for f in ('verify_table1_CANONICAL_FINAL.json','fig_traces.json','myoleg_eval_core.py','myoleg_hybrid_env.py','myoleg_torque_env_v3.py'):
                assert r['inputs_sha256'][f]==sha(frozen/f)
            assert index[r['checkpoint']]==r['checkpoint_sha256']
            assert r['checkpoint']==record['metadata']['checkpoint'].replace('\\','/').removeprefix('./')
            assert [x['steps']for x in ep]==record['sample']['lengths']
            assert [x['return']for x in ep]==record['sample']['returns']
            assert abs(col95[-1]-record['sample']['saturation_pct'])<1e-12
            assert abs(col95[-1]-record['sat_stoch'])<1e-12
        print('seed',i,'  n =',n,'  |a| >= 0.90: %.8f%%  |a| >= 0.95: %.8f%%'%(col90[-1],col95[-1]))
    assert rows[0]['figure_2A_motor_300_steps_matched'] and (rows[0]['trace_hits_090'],rows[0]['trace_components'])==(433,4200)
    summary={k:[mean(v),stdev(v)]for k,v in [('0.90',col90),('0.95',col95)]}
    assert [round(v,2) for pair in summary.values() for v in pair]==[10.21,.15,9.49,.10]
    for key,stats in summary.items():print('  |a| >= '+key+'   %.2f%% +/- %.2f%%'%tuple(stats))
    print('PASS: 90 episodes, %d motor components, both thresholds and sample SD.'%sum(x['n_components']for x in rows))
    if repo:print('PASS: checkpoint digests, Table 1 episode lengths, returns and strict-margin occupancies match the original records.')
    return summary
if __name__=='__main__':
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument('--records',type=Path,default=base/'records')
    opt.add_argument('--repo',type=Path,help='Optional project directory containing original/ and checkpoints.json')
    cfg=opt.parse_args()
    run(cfg.records,cfg.repo)
