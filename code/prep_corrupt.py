"""Build the corrupted NIH-test cache (protocol v0.5). Selects the frozen test subsample, applies each of 10 families x 3 severities at NATIVE resolution, then resizes to 224 (bilinear), stores uint8.
usage: python prep_corrupt.py NIH_DIR OUT_DIR [N_SUB=8000]. Output: test_sub.csv, clean224.npy [N,224,224], corr224_{family}_{sev}.npy. Parallel over images with 4 procs."""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); import corruptions as C, train as TR
def work(args):
    p, name = args; a = np.asarray(Image.open(p).convert("L"), np.uint8); rs = lambda x: np.asarray(Image.fromarray(x).resize((224, 224), Image.BILINEAR), np.uint8)
    return [rs(a)] + [rs(C.apply(a, f, s, name)) for f in C.FAMILIES for s in C.SEV]
if __name__ == "__main__":
    nih, out = sys.argv[1:3]; n_sub = int(sys.argv[3]) if len(sys.argv) > 3 else 8000; os.makedirs(out, exist_ok=True)
    _, _, test = TR.load_split(nih); sub = test.sample(n=min(n_sub, len(test)), random_state=9).sort_values("Image Index").reset_index(drop=True)   # uniform random, seed 9
    sub[["Image Index", "pid"] + TR.FIND].to_csv(f"{out}/test_sub.csv", index=False)
    paths = {os.path.basename(q): q for q in glob.glob(f"{nih}/images_*/images/*.png")}; keys = ["clean"] + [f"{f}_{s}" for f in C.FAMILIES for s in C.SEV]
    mm = {k: np.lib.format.open_memmap(f"{out}/{k}.npy", mode="w+", dtype=np.uint8, shape=(len(sub), 224, 224)) for k in keys}
    with Pool(4) as pool:
        for i, res in enumerate(pool.imap(work, [(paths[n], n) for n in sub["Image Index"]], chunksize=8)):
            for k, a in zip(keys, res): mm[k][i] = a
            if i % 500 == 0: print(i, flush=True)
    [m.flush() for m in mm.values()]; print("done", len(sub), C.suite_hash())
