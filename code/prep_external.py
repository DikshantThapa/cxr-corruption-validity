"""Cache an external cohort at 224x224 uint8 (grayscale, bilinear) in label-CSV row order.
usage: python prep_external.py LABELS.csv IMAGE_ROOT OUT.npy   (CSV columns image,patient,Cardiomegaly,Effusion; image resolved by recursive filename search under IMAGE_ROOT)"""
import sys, os, numpy as np, pandas as pd
from PIL import Image
csv, root, out = sys.argv[1:4]; df = pd.read_csv(csv); idx = {}
for d, _, fs in os.walk(root):
    for f in fs: idx[f] = os.path.join(d, f)
miss = [n for n in df["image"] if n not in idx]; assert not miss, f"{len(miss)} missing, e.g. {miss[:3]}"
X = np.stack([np.asarray(Image.open(idx[n]).convert("L").resize((224, 224), Image.BILINEAR), np.uint8) for n in df["image"]]); np.save(out, X); print("saved", X.shape)
