#!/bin/bash
# Tiny end-to-end smoke test on Kaggle (interactive, minutes). usage: bash smoke.sh  (repo at /kaggle/working/repo)
set -x; R=/kaggle/working/repo/code; NIH=/kaggle/input/datasets/nih-chest-xrays/data; O=/kaggle/input/datasets/raddar/chest-xrays-indiana-university; W=/kaggle/working/smoke; mkdir -p $W
python $R/prep_cache.py $NIH $W/cache 4000 || exit 1
python $R/prep_corrupt.py $NIH $W/corr 200 || exit 2
python $R/openi_labels.py $O $W/openi.csv || exit 3
python $R/prep_external.py $W/openi.csv $O/images $W/openi.npy || exit 4
python $R/job_chunk.py densenet121 $NIH $W/cache $W/corr $W/openi.npy $W/openi.csv $W/out 1 200 || exit 5
python - <<'P'
import numpy as np; d = np.load('/kaggle/working/smoke/out/scores_densenet121.npz'); print({k: d[k].shape for k in list(d.files)[:6]}, len(d.files))
P
echo SMOKE_DONE
