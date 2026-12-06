"""One-time: decode all NIH PNGs, grayscale, resize 224 bilinear, store uint8 memmap in Data_Entry order.
usage: python prep_cache.py NIH_DIR OUT_DIR   (about 20 min on 4 CPUs; output about 5.6 GB)"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
def load(p): return np.asarray(Image.open(p).convert("L").resize((224, 224), Image.BILINEAR), np.uint8)
if __name__ == "__main__":
    nih, out = sys.argv[1:3]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else 0; os.makedirs(out, exist_ok=True)
    df = pd.read_csv(f"{nih}/Data_Entry_2017.csv"); paths = {os.path.basename(p): p for p in glob.glob(f"{nih}/images_*/images/*.png")}
    names = list(df["Image Index"])[:lim or None]; assert all(n in paths for n in names), "missing images"
    mm = np.lib.format.open_memmap(f"{out}/nih224.npy", mode="w+", dtype=np.uint8, shape=(len(names), 224, 224))
    with Pool(4) as pool:
        for i, a in enumerate(pool.imap(load, [paths[n] for n in names], chunksize=64)):
            mm[i] = a
            if i % 10000 == 0: print(i, flush=True)
    mm.flush(); df[["Image Index"]].iloc[:len(names)].to_csv(f"{out}/nih224_index.csv", index=False); print("done", mm.shape)
