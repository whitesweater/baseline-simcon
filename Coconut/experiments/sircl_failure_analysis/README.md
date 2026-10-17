# Matched COCONUT + SIRCL failure analysis

This harness replaces the provenance-confounded trajectory config with a
matched experiment in the standard `Coconut` wrapper.

## Prepared design

The full design below was generated but was cancelled before any formal job
started after the user reduced the experiment scope. Only the completed smoke,
scale-calibration, and 32-sample artifact-export checks remain in scope.

- Backbone: LLaMA-3.2-1B-Instruct.
- Domains: GSM8K-Aug and CommonsenseQA-CoT.
- Seeds: 0, 1, 2.
- Curriculum: `c_thought=2`, `max_latent_stage=3`,
  `epochs_per_stage=3`; the fully implicit trajectory has exactly six states.
- Arms: the same parent checkpoint, data order, optimizer, schedule, and task
  objective. We run the reported `R=2.0, λ=0.1` arm plus a scale-calibrated arm
  selected by the smoke probes (`R=70` for GSM8K-Aug, `R=36` for
  CommonsenseQA-CoT, `λ=0.001` for GSM8K-Aug, and `λ=0.0001` for
  CommonsenseQA-CoT). The baseline computes the same diagnostics with `λ=0`.
- Evaluation: greedy decoding, paired per-item predictions, raw float16
  trajectories, CC/CW/WC/WW transitions, exact McNemar, paired and
  hierarchical bootstrap intervals, Holm correction, and a pre-registered
  practical-equivalence margin of ±1 percentage point.

The generated run root is:

`CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724`

## Promotion sequence

1. `prepare_commonsense.py` materializes the already-cached CoT data and records
   hashes.
2. `generate_configs.py` creates 54 immutable smoke/formal/eval configs plus an
   experiment manifest.
3. `submit_smoke.sh` runs unit tests and three-step CoT, baseline, and SIRCL
   GPU checks on the `debug` partition.
4. `slurm_eval_smoke.sbatch` validates real LLaMA generation, the six-state
   gate, per-item predictions, and raw trajectory export.
5. The formal 3-seed matrix was submitted and then cancelled at zero runtime;
   its job IDs are retained only as an audit record.

Current state and exact job IDs are written to `status/STATUS.md` under the run
root. The smoke-derived scale evidence and rejected calibration settings are
recorded in `analysis/calibration_summary.md`; the claim/evidence boundary is
tracked in `analysis/preliminary_interpretation.md`. Generated checkpoints,
predictions, raw trajectories, logs, and result files remain outside Git.
