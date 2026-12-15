"""Aggregate the predeclared Dog coefficient supplement by training seed.

Original results are read only. Missing jobs are expected with --allow-partial.
Production supplements are read only after their atomically published job status
is complete. Committed invalid results always fail. Error bars are sample SD.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
COEFFICIENTS = (0.0003, 0.001, 0.003)
NEW_COEFFICIENTS = (0.0003, 0.003)
MODES = ('latent', 'executed')
SEEDS = (0, 1, 2)
HORIZON = 3000320
METRICS = ('log_std_mean', 'P10', 'P11', 'P01', 'R_stoch', 'R_det', 'mean_abs_mu')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def group_id(mode, coefficient):
    return f'{mode}_c{coefficient:g}'


def expected_inputs(project, new_results):
    items = []
    for mode in ('latent', 'executed', 'none'):
        coefficient = 0.0 if mode == 'none' else 0.001
        for seed in SEEDS:
            items.append((project / f'dogeval_{mode}_s{seed}.json', mode,
                          coefficient, seed, 'original'))
    for coefficient in NEW_COEFFICIENTS:
        for mode in MODES:
            for seed in SEEDS:
                name = f'dogeval_dog_{mode}_c{coefficient:g}_s{seed}_{HORIZON}.json'
                items.append((new_results / name, mode, coefficient, seed, 'supplement'))
    return items


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label}: expected finite numeric value, got {value!r}')
    return float(value)


def close(actual, expected, label, tolerance=1e-10):
    if not math.isclose(finite(actual, label), expected, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(f'{label}: {actual!r} != {expected!r}')


def validate_input(path, mode, coefficient, seed, origin, project):
    data = json.loads(path.read_text(encoding='utf-8'))
    meta = data['run_metadata']
    expected = dict(protocol='dog-eval-v1', entropy_mode=mode, train_seed=seed,
                    checkpoint_steps=HORIZON, n_episodes=30, reset_seed_base=0,
                    max_steps=1000, obs_norm_restored_and_frozen=True,
                    reward_normalisation_applied=False, mean_penalty='none',
                    env_id='dm_control/dog-stand-v0', action_noise_rng='numpy.random.RandomState',
                    action_noise_seed_per_episode=True, torch_seed_per_episode=True)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'{path.name}: metadata {key}={meta.get(key)!r}; expected {value!r}')
    close(meta['ent_coef'], coefficient, 'entropy coefficient', 1e-12)
    close(meta.get('penalty_lambda', 0), 0, 'penalty lambda')
    close(meta['u_star'], math.atanh(0.9), 'boundary threshold', 1e-12)
    close(meta['control_hz'], 1 / 0.015, 'control frequency')
    if 'entropy_samples' in meta and meta['entropy_samples'] != 4:
        raise ValueError(f'{path.name}: entropy_samples is not 4')
    for execution, reference in (('stochastic', 'P11'), ('deterministic', 'P10')):
        row = data[execution]
        if row.get('n_episodes') != 30 or row.get('execution') != execution:
            raise ValueError(f'{path.name}: invalid {execution} episode metadata')
        returns = [finite(v, 'episode return') for v in row['returns']]
        if len(returns) != 30 or row['lengths'] != [1000] * 30:
            raise ValueError(f'{path.name}: incomplete {execution} episode vectors')
        close(row['R_mean'], statistics.mean(returns), 'return average', 1e-8)
        close(row['length_mean'], 1000, 'episode length')
        same_state = row['same_state']
        if same_state['analytic_reference'] != reference:
            raise ValueError(f'{path.name}: wrong {execution} analytic reference')
        for metric in ('P10', 'P11', 'P01', 'sat_realized'):
            value = finite(same_state[metric], metric)
            if not 0 <= value <= 100:
                raise ValueError(f'{path.name}: {metric} outside [0,100]')
        close(same_state['analytic_minus_realized'],
              same_state[reference] - same_state['sat_realized'], 'analytic discrepancy', 1e-8)
        if execution == 'deterministic':
            close(same_state['analytic_minus_realized'], 0, 'deterministic identity', 1e-8)
    logstd = [finite(v, 'log standard deviation') for v in data['log_std']['per_dim']]
    if len(logstd) != 38:
        raise ValueError(f'{path.name}: expected 38 action dimensions')
    close(data['log_std']['mean'], statistics.mean(logstd), 'mean log standard deviation', 1e-6)
    metrics = dict(log_std_mean=finite(data['log_std']['mean'], 'log_std_mean'),
                   R_stoch=finite(data['stochastic']['R_mean'], 'R_stoch'),
                   R_det=finite(data['deterministic']['R_mean'], 'R_det'),
                   mean_abs_mu=finite(data['stochastic']['mean_abs_mu'], 'mean_abs_mu'))
    metrics.update({key: finite(data['stochastic']['same_state'][key], key)
                    for key in ('P10', 'P11', 'P01')})
    checkpoint = Path(meta['checkpoint'])
    if not checkpoint.is_absolute():
        checkpoint = project / checkpoint
    provenance = dict(evaluation_path=str(path.resolve()), evaluation_sha256=sha(path),
                      checkpoint_path=str(checkpoint),
                      reported_checkpoint_sha256_12=meta.get('checkpoint_sha256_12'),
                      reported_evaluator_sha256_12=meta.get('script_sha256_12'),
                      checkpoint_file_present=checkpoint.is_file(),
                      entropy_samples_in_eval=meta.get('entropy_samples'),
                      note='K=4 is checked by the training manager; legacy evaluation JSON does not record K.')
    if checkpoint.is_file():
        provenance['checkpoint_sha256'] = sha(checkpoint)
        if provenance['checkpoint_sha256'][:12] != meta.get('checkpoint_sha256_12'):
            raise ValueError(f'{path.name}: checkpoint hash mismatch')
    return dict(mode=mode, coefficient=coefficient, seed=seed, origin=origin,
                group=group_id(mode, coefficient), metrics=metrics, provenance=provenance)


def describe(values):
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values) > 1 else None)


def aggregate(project, new_results, require_complete=False,
              enforce_completion_markers=None, marker_dir=None):
    if enforce_completion_markers is None:
        enforce_completion_markers = new_results.resolve() == (ROOT / 'results' / 'sweep').resolve()
    marker_dir = Path(marker_dir) if marker_dir is not None else ROOT / 'status' / 'sweep'
    runs, missing = [], []
    for path, mode, coefficient, seed, origin in expected_inputs(project, new_results):
        pending = dict(path=str(path), mode=mode, coefficient=coefficient, seed=seed, origin=origin)
        if origin == 'supplement' and enforce_completion_markers:
            job_id = f'dog_{mode}_c{coefficient:g}_s{seed}_{HORIZON}'
            marker = marker_dir / (job_id + '.json')
            status = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
            if status.get('status') != 'complete':
                pending.update(reason='awaiting_completed_job_marker', job_status=status.get('status', 'missing'),
                               marker_path=str(marker), evaluation_file_present=path.is_file())
                missing.append(pending)
                continue
        if not path.is_file():
            pending.update(reason='missing_evaluation_file')
            missing.append(pending)
            continue
        runs.append(validate_input(path, mode, coefficient, seed, origin, project))
    if require_complete and missing:
        raise ValueError(f'Missing {len(missing)} of 21 required canonical evaluations; first: {missing[0]["path"]}')
    groups = []
    for mode, coefficient in [('none', 0.0)] + [(m, c) for c in COEFFICIENTS for m in MODES]:
        selected = sorted([r for r in runs if r['mode'] == mode and r['coefficient'] == coefficient],
                          key=lambda r: r['seed'])
        seeds = [r['seed'] for r in selected]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f'Duplicate training seed in {group_id(mode, coefficient)}')
        groups.append(dict(group=group_id(mode, coefficient), mode=mode, coefficient=coefficient,
                           seeds=seeds, n=len(seeds), complete=seeds == list(SEEDS),
                           metrics={metric: describe([r['metrics'][metric] for r in selected])
                                    for metric in METRICS}))
    by_group = {g['group']: {r['seed']: r for r in runs if r['group'] == g['group']} for g in groups}
    differences = []
    for coefficient in COEFFICIENTS:
        pairs = [('executed', coefficient, 'latent', coefficient),
                 ('latent', coefficient, 'none', 0.0), ('executed', coefficient, 'none', 0.0)]
        for left_mode, left_c, right_mode, right_c in pairs:
            left_id, right_id = group_id(left_mode, left_c), group_id(right_mode, right_c)
            left, right = by_group[left_id], by_group[right_id]
            seeds = sorted(set(left) & set(right))
            per_seed = [dict(seed=seed, metrics={metric: left[seed]['metrics'][metric] - right[seed]['metrics'][metric]
                                                for metric in METRICS}) for seed in seeds]
            differences.append(dict(comparison=f'{left_id}_minus_{right_id}', left_group=left_id,
                                    right_group=right_id, coefficient=coefficient, seeds=seeds, n=len(seeds),
                                    complete=seeds == list(SEEDS), per_seed=per_seed,
                                    metrics={metric: describe([r['metrics'][metric] for r in per_seed])
                                             for metric in METRICS}))
    return dict(protocol='tmlr-coefficient-summary-v1', generated_utc=datetime.now(timezone.utc).isoformat(),
                status='complete' if not missing else 'partial', expected_evaluations=21,
                completed_original=sum(r['origin'] == 'original' for r in runs),
                completed_supplement=sum(r['origin'] == 'supplement' for r in runs),
                missing=missing, groups=groups, paired_differences=differences, runs=runs,
                statistical_unit='independent training seed; three planned seeds per group',
                uncertainty='sample SD (ddof=1) across training seeds, not SEM or confidence intervals',
                comparison_note='Paired differences use matching training-seed IDs; no p-values or population inference.',
                baseline_note='Original c=0.001 and no-entropy results are reused. No-entropy references are not new replicates.',
                scope='Dog-Stand at the tested coefficients, K=4, fixed 3,000,320-step horizon.',
                publication_gate=dict(enforced=enforce_completion_markers, marker_directory=str(marker_dir),
                                      rule='Production supplement JSON is read only after the training manager atomically '
                                           'publishes status=complete following evaluation validation. Uncommitted files '
                                           'are pending even when present; completed invalid records fail.'),
                summary_script=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)))


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(text, encoding='utf-8')
    os.replace(temp, path)


def save_csv(summary, output):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['row_type', 'group_or_comparison', 'coefficient', 'n_training_seeds',
                     'complete_three_seeds', 'metric', 'mean', 'sample_sd', 'unit'])
    for row_type, rows, key in [('group', summary['groups'], 'group'),
                               ('paired_difference', summary['paired_differences'], 'comparison')]:
        for row in rows:
            for metric in METRICS:
                stat = row['metrics'][metric]
                unit = 'percentage_points' if metric in ('P10', 'P11', 'P01') else ('nats' if metric == 'log_std_mean' else 'raw_return' if metric.startswith('R_') else 'latent_action')
                writer.writerow([row_type, row[key], row['coefficient'], row['n'], row['complete'],
                                 metric, stat['mean'], stat['sample_sd'], unit])
    atomic_text(output, buffer.getvalue())


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    colors = {'latent': '#31688e', 'executed': '#d8642c'}
    labels = {'latent': r'Latent $H(u)$', 'executed': r'Executed $H(a)$'}
    panels = [('log_std_mean', r'Mean $\log\sigma$'), ('P10', r'Mean-only occupancy $P_{10}$ (%)'),
              ('P11', r'Total occupancy $P_{11}$ (%)'), ('R_stoch', 'Stochastic return')]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), constrained_layout=False)
    baseline = next(g for g in summary['groups'] if g['mode'] == 'none')
    for ax, (metric, ylabel) in zip(axes.flat, panels):
        if baseline['complete']:
            stat = baseline['metrics'][metric]
            ax.axhspan(stat['mean'] - stat['sample_sd'], stat['mean'] + stat['sample_sd'],
                       color='#777777', alpha=0.12, linewidth=0)
            ax.axhline(stat['mean'], color='#777777', linestyle='--', linewidth=1.2)
        for mode in MODES:
            groups = sorted([g for g in summary['groups'] if g['mode'] == mode and g['complete']],
                            key=lambda g: g['coefficient'])
            x = [g['coefficient'] for g in groups]
            means = [g['metrics'][metric]['mean'] for g in groups]
            sds = [g['metrics'][metric]['sample_sd'] for g in groups]
            if groups:
                ax.errorbar(x, means, yerr=sds, fmt='o-', markersize=5.5, capsize=4,
                            color=colors[mode], linewidth=1.7, zorder=4)
            complete_ids = {g['group'] for g in groups}
            for run in summary['runs']:
                if run['group'] in complete_ids:
                    jitter = 10 ** ((run['seed'] - 1) * 0.024)
                    ax.scatter(run['coefficient'] * jitter, run['metrics'][metric], s=20,
                               color=colors[mode], alpha=0.65, linewidths=0, zorder=5)
        ax.set_xscale('log')
        ax.set_xlim(0.00024, 0.00375)
        ax.set_xticks(COEFFICIENTS, [r'$3\times10^{-4}$', r'$10^{-3}$', r'$3\times10^{-3}$'])
        ax.set_xlabel('Entropy coefficient')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.18)
        ax.spines[['top', 'right']].set_visible(False)
    qualifier = '' if summary['status'] == 'complete' else ' (partial; complete groups only)'
    fig.suptitle('Dog-Stand: entropy-coefficient sensitivity' + qualifier, fontsize=14, y=0.99)
    legend = [Line2D([0], [0], color=colors[m], marker='o', label=labels[m]) for m in MODES]
    legend.append(Patch(facecolor='#777777', alpha=0.25, label='No entropy: mean ± sample SD'))
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 0.947), ncol=3, frameon=False)
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.10, right=0.98, hspace=0.38, wspace=0.28)
    fig.text(0.5, 0.045, 'Dots: individual training seeds (small horizontal jitter). Lines/error bars: mean ± sample SD, n=3.\n'
             r'Original $c=10^{-3}$ and no-entropy results reused; new runs use $K=4$ and 3,000,320 steps.'
             + f'  Supplement: {summary["completed_supplement"]}/12 evaluations.',
             ha='center', va='center', fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + f'.{os.getpid()}.tmp')
    fig.savefig(temp, format='png', dpi=180, facecolor='white')
    plt.close(fig)
    os.replace(temp, output)


def self_test():
    """Check coefficient grouping, paired SD, missing jobs and invalid metadata."""
    with tempfile.TemporaryDirectory(prefix='dog_sweep_summary_test_', dir=str(ROOT)) as temp:
        if Path(temp).resolve().parent != ROOT:
            raise ValueError('Temporary test directory escaped the supplement workspace')
        project, new = Path(temp) / 'original', Path(temp) / 'new'
        project.mkdir()
        new.mkdir()
        for path, mode, coefficient, seed, _ in expected_inputs(project, new):
            value = 100 * coefficient + seed + (10 if mode == 'executed' else 0)
            meta = dict(protocol='dog-eval-v1', entropy_mode=mode, train_seed=seed, ent_coef=coefficient,
                        checkpoint_steps=HORIZON, n_episodes=30, reset_seed_base=0, max_steps=1000,
                        obs_norm_restored_and_frozen=True, reward_normalisation_applied=False,
                        mean_penalty='none', penalty_lambda=0, env_id='dm_control/dog-stand-v0',
                        action_noise_rng='numpy.random.RandomState', action_noise_seed_per_episode=True,
                        torch_seed_per_episode=True, u_star=math.atanh(0.9), control_hz=1 / 0.015,
                        checkpoint='not_present.pt', checkpoint_sha256_12='synthetic', script_sha256_12='synthetic')
            rows = {}
            for execution, reference in [('stochastic', 'P11'), ('deterministic', 'P10')]:
                rows[execution] = dict(execution=execution, n_episodes=30, returns=[value] * 30,
                                       lengths=[1000] * 30, length_mean=1000, R_mean=value, mean_abs_mu=value,
                                       same_state=dict(P10=value, P11=value, P01=value, sat_realized=value,
                                                       analytic_reference=reference, analytic_minus_realized=0))
            path.write_text(json.dumps(dict(run_metadata=meta, log_std=dict(mean=value, per_dim=[value] * 38),
                                            **rows)), encoding='utf-8')
        summary = aggregate(project, new, require_complete=True, enforce_completion_markers=False)
        assert summary['completed_supplement'] == 12 and len(summary['groups']) == 7
        assert all(abs(g['metrics']['R_stoch']['sample_sd'] - 1) < 1e-12 for g in summary['groups'])
        for row in summary['paired_differences']:
            if row['right_group'].startswith('latent'):
                assert abs(row['metrics']['R_stoch']['mean'] - 10) < 1e-12
                assert row['metrics']['R_stoch']['sample_sd'] < 1e-12
        target = new / f'dogeval_dog_latent_c0.0003_s0_{HORIZON}.json'
        valid = target.read_text(encoding='utf-8')
        bad = json.loads(valid)
        bad['run_metadata']['ent_coef'] = 0.003
        target.write_text(json.dumps(bad), encoding='utf-8')
        try:
            aggregate(project, new, enforce_completion_markers=False)
        except ValueError:
            pass
        else:
            raise AssertionError('Incorrect coefficient was accepted')
        target.unlink()
        partial = aggregate(project, new, enforce_completion_markers=False)
        assert partial['status'] == 'partial' and partial['completed_supplement'] == 11
        assert len([g for g in partial['groups'] if g['complete']]) == 6
        try:
            aggregate(project, new, require_complete=True, enforce_completion_markers=False)
        except ValueError:
            pass
        else:
            raise AssertionError('Missing result passed strict mode')
        markers = Path(temp) / 'markers'
        markers.mkdir()
        for path, mode, coefficient, seed, origin in expected_inputs(project, new):
            if origin == 'supplement':
                marker = markers / f'dog_{mode}_c{coefficient:g}_s{seed}_{HORIZON}.json'
                marker.write_text(json.dumps({'status': 'complete'}), encoding='utf-8')
        target.write_text('{incomplete JSON', encoding='utf-8')
        target_marker = markers / f'dog_latent_c0.0003_s0_{HORIZON}.json'
        target_marker.write_text(json.dumps({'status': 'evaluating'}), encoding='utf-8')
        gated = aggregate(project, new, enforce_completion_markers=True, marker_dir=markers)
        assert gated['completed_supplement'] == 11 and gated['missing'][0]['evaluation_file_present']
        assert gated['missing'][0]['reason'] == 'awaiting_completed_job_marker'
        target_marker.write_text(json.dumps({'status': 'complete'}), encoding='utf-8')
        try:
            aggregate(project, new, enforce_completion_markers=True, marker_dir=markers)
        except ValueError:
            pass
        else:
            raise AssertionError('Committed malformed JSON was accepted')
        save_csv(partial, Path(temp) / 'summary.csv')
        plot(partial, Path(temp) / 'summary.png')
    print('Self-test passed: coefficient isolation, sample SD, paired differences, partial handling and publication gate.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--allow-partial', action='store_true', help='Expected missing jobs are reported without error.')
    mode.add_argument('--require-complete', action='store_true', help='Require all 12 new and 9 original evaluations.')
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--new-results-dir', type=Path, default=ROOT / 'results' / 'sweep')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    summary = aggregate(args.project_root.resolve(), args.new_results_dir.resolve(), args.require_complete)
    output = args.output_dir.resolve()
    atomic_text(output / 'sweep_summary.json', json.dumps(summary, indent=2, allow_nan=False))
    save_csv(summary, output / 'sweep_summary.csv')
    plot(summary, output / 'sweep_summary.png')
    print(f'{summary["status"]}: {summary["completed_supplement"]}/12 new, '
          f'{summary["completed_original"]}/9 original; {len(summary["missing"])} missing. Outputs: {output}')


if __name__ == '__main__':
    main()
