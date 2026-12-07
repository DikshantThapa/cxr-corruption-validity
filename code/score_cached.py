"""Score ALL checkpoints in a directory on cached arrays (protocol v0.5). Conditions outer loop, models inner, so each cached array is read once.
usage: python score_cached.py --ckpt DIR --corr CORR_DIR --ext openi=EXT.npy:LABELS.csv [--ext ...] --out OUT.npz [--limit N]
CORR_DIR holds clean.npy, {family}_{sev}.npy (N,224,224 uint8) and test_sub.csv. Saves float16 probabilities."""
import argparse, glob, json, os, sys, numpy as np, pandas as pd, torch, timm
sys.path.insert(0, os.path.dirname(__file__)); import train as TR, corruptions as C
M, S = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
@torch.no_grad()
def run(models, arr, dev, lim):
    n = len(arr) if not lim else min(lim, len(arr)); out = {k: [] for k in models}
    for i in range(0, n, 256):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:min(i + 256, n)])).to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1); x = (x - M.to(dev)) / S.to(dev)
        for k, m in models.items():
            with torch.autocast(dev.split(":")[0]): out[k].append(torch.sigmoid(m(x)).float().cpu().numpy())
    return {k: np.concatenate(v).astype(np.float16) for k, v in out.items()}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--corr"); ap.add_argument("--ext", action="append", default=[]); ap.add_argument("--out"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--gpu", type=int, default=0); a = ap.parse_args()
    dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"; models = {}
    for j in sorted(glob.glob(f"{a.ckpt}/*.json")):
        meta = json.load(open(j))
        if "args" not in meta: continue  # skip dataset-metadata.json and other non-model files
        m = timm.create_model(TR.ARCH[meta["args"]["arch"]], pretrained=False, num_classes=len(TR.FIND)); m.load_state_dict(torch.load(j.replace(".json", ".pt"), map_location="cpu")); models[meta["name"]] = m.to(dev).eval()
    print(len(models), "models", flush=True); res = {"models": np.array(sorted(models)), "suite_hash": C.suite_hash()}
    sub = pd.read_csv(f"{a.corr}/test_sub.csv"); lim = a.limit; n = lim or len(sub); res["nih_y"] = sub[TR.FIND].values[:n]; res["nih_pid"] = sub["pid"].values[:n]
    conds = ["clean"] + [f"{f}_{s}" for f in C.FAMILIES for s in C.SEV]
    for c in conds:
        r = run(models, np.load(f"{a.corr}/{c}.npy", mmap_mode="r"), dev, lim)
        for k in models: res[f"{k}|nih_{c}"] = r[k]
        print(c, flush=True)
    for spec in a.ext:
        name, rest = spec.split("=", 1); npy, csv = rest.split(":"); df = pd.read_csv(csv); res[f"{name}_y"] = df[TR.FIND].values; res[f"{name}_pid"] = df["patient"].values
        r = run(models, np.load(npy, mmap_mode="r"), dev, lim)
        for k in models: res[f"{k}|{name}"] = r[k]
        print(name, flush=True)
    np.savez_compressed(a.out, **res); print("saved", a.out)
if __name__ == "__main__": main()
