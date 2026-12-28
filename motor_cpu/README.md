# Motor occupancy at two margins on the same CPU rollouts

This addendum supports the motor comparison in the Introduction and Section 5.1 in *Where Entropy Is Measured Matters*. It leaves the Table 1 entries and the original heatmaps unchanged. The three CPU evaluations use the same 78,000,000-step motor checkpoints as Table 1. No optimization is performed.

| Fraction of the full motor range | Threshold on the executed action | Mean ± sample SD across three runs |
| --- | --- | --- |
| 5% | abs(a) ≥ 0.90 | 10.21% ± 0.15% |
| 2.5% | abs(a) ≥ 0.95 | 9.49% ± 0.10% |

Each motor command is in [−1, 1]. For each of the three checkpoints, the CPU evaluator runs the stochastic policy for 30 episodes, using episode seeds 0 through 29 for reset and Torch sampling. It counts both thresholds on the identical executed action array. Each episode contributes its realized number of steps times 14 components. We divide the sum of hits by the sum of components within each checkpoint, then take the unweighted mean and sample standard deviation across the three checkpoint percentages. The evaluation contains 1,233,764 components in total.

The 90 episode lengths and returns match the corresponding stored entries in original/verify_table1_CANONICAL_FINAL.json. The percentage at the stricter threshold matches each original Table 1 record within floating-point precision. The first 300 steps of the motor trace for motor checkpoint 0 and reset seed 0 match the corresponding entries in original/fig_traces.json exactly. Its rounded 10% label represents 433 of 4,200 components in that segment. Section 5.1 reports the full three-run statistics. Figure 2A illustrates one 300-step segment.

The earlier 10.12% ± 0.06% value in `original/motor_margin_s*.json` is reproducible with CUDA sampling. The older `original/verify_release.py` checks those frozen CUDA records. This CPU comparison uses the canonical Table 1 sampling device to hold trajectories fixed when the threshold changes. The two device-specific results are kept separate.

## Verify the included counts

Run from this directory with Python 3.9 or later. The first command uses only the standard library and the three JSON records. The second also verifies input digests, the Table 1 records and the archived trace count against a local checkout of the project. The original inputs and checkpoint index are identical in v1.0.0 and v1.1.6.

~~~sh
python verify_cpu.py
python verify_cpu.py --repo /path/to/policy-geometry-ppo-entropy
~~~

## Replay from the checkpoints

The replay uses the original project environment, the original hybrid MuJoCo model and its assets, CMU motion 02_01.c3d, and the three motor checkpoints extracted from MyoLeg_controls.zip. See the [repository](https://github.com/hyy2566/policy-geometry-ppo-entropy) and [v1.1.6 release](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.6). These inputs are external to this addendum. The JSON records contain software versions and SHA-256 digests of the code, weights, XML, motion input and concatenated executed actions. The action digest uses row-major little-endian float64 values in episode order.

~~~sh
python replay_cpu.py --repo /path/to/policy-geometry-ppo-entropy --weights /path/to/extracted/controls --c3d /path/to/02_01.c3d --xml /path/to/myolegs_hybrid.xml --out replayed
python verify_cpu.py --records replayed --repo /path/to/policy-geometry-ppo-entropy
~~~

The output directory must be new. The replay verifies the original checkpoint digests and uses the repository's canonical evaluator. Differences in software versions or simulator assets can affect trajectory reproduction. SHA256SUMS.txt covers this addendum's files.
