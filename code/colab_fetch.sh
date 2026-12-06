#!/usr/bin/env bash
# Colab: pull finished Kaggle notebook outputs (caches) into /content/data. Needs KAGGLE_USERNAME/KAGGLE_KEY in env (Colab Secrets); never written to disk by this script.
set -ex
pip -q install kaggle timm scikit-learn
mkdir -p /content/data/j0 /content/data/j1
kaggle kernels output dikshantthapa3/notebook3b9566cb58 -p /content/data/j0
kaggle kernels output dikshantthapa3/notebookab52041350 -p /content/data/j1
ls -la /content/data/j0 /content/data/j1
