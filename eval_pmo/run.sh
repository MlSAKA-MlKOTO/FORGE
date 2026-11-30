#!/bin/bash
#SBATCH --job-name=pmo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
CUDA_VISIBLE_DEVICES=3 \
python reinvent_optimize.py --config_default reinvent_hparams.yaml --output_dir result/whole5
