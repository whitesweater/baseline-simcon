#!/usr/bin/env bash
#SBATCH --job-name=watch-llama1b-ms
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=1-00:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/monitor/llama1b_multiseed_final/slurm_%j.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/monitor/llama1b_multiseed_final/slurm_%j.err

set -u

repo_root="/data/user/yhao481/proj/baseline"
cd "${repo_root}"

exec bash CODI/train_on_gsm8k_dataset/monitor_llama1b_multiseed_final.sh "${repo_root}"
