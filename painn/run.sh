#!/bin/bash
#SBATCH -J painn
#SBATCH -p standard
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 24
#SBATCH --gres=gpu:1
#SBATCH -o output.log
#SBATCH -e error.log

srun python3 train.py