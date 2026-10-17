#!/usr/bin/env bash
#SBATCH -p long_cpu
#SBATCH -J coco_sircl_watch
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_monitor.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_monitor.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=2G
#SBATCH --time=14-00:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline

set -euo pipefail

exec /hpc2hdd/home/yhao481/jhupload/proj/baseline/.venv/bin/python \
  /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut/experiments/sircl_failure_analysis/monitor.py
