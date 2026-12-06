"""Score ONE Panel A checkpoint (protocol v0.4). Writes npz of probabilities for: NIH-test clean, NIH-test x 10 families x 3 severities, and each external cohort (clean).
usage: python score.py --ckpt DIR/name.pt --nih NIH_DIR --ext openi=CSV,IMGDIR [--ext padchest=CSV,IMGDIR] --out OUT_DIR [--max_n 0]
External CSV must have columns: image (file name), patient, Cardiomegaly, Effusion (0/1, frozen frontal one-per-study rows from the label-gate step).
Corruptions are applied to the NATIVE-resolution grayscale image BEFORE resizing, via corruptions.py (same pixels for every model)."""
import argparse, os, sys, glob, json, numpy as np, pandas as pd, torch, timm
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); import corruptions as C, train as TR
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def prep(arr):  # uint8 HxW -> tensor 3x224x224 (same as train eval transform: resize, replicate gray, normalise)
    im = np.asarray(Image.fromarray(arr).resize((224, 224), Image.BILINEAR), np.float32) / 255.
    return torch.from_numpy(((np.stack([im] * 3, -1) - MEAN) / STD).transpose(2, 0, 1))
@torch.no_grad()
def predict(model, arrs):
    out = []
    for i in range(0, len(arrs), 128): out.append(torch.sigmoid(model(torch.stack([prep(a) for a in arrs[i:i + 128]]).cuda().float())).cpu().numpy())
    return np.concatenate(out)
def load_gray(p): return np.asarray(Image.open(p).convert("L"), np.uint8)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--nih"); ap.add_argument("--ext", action="append", default=[]); ap.add_argument("--out"); ap.add_argument("--max_n", type=int, default=0); a = ap.parse_args()
    meta = json.load(open(a.ckpt.replace(".pt", ".json"))); arch = TR.ARCH[meta["args"]["arch"]]
    model = timm.create_model(arch, pretrained=False, num_classes=len(TR.FIND)); model.load_state_dict(torch.load(a.ckpt, map_location="cpu")); model.cuda().eval()
    paths = {os.path.basename(p): p for p in glob.glob(f"{a.nih}/images_*/images/*.png")}
    _, _, test = TR.load_split(a.nih); test = test.reset_index(drop=True)
    if a.max_n: test = test.iloc[:a.max_n]
    res = dict(nih_y=test[TR.FIND].values, nih_pid=test.pid.values, nih_clean=None); imgs = [load_gray(paths[n]) for n in test["Image Index"]]
    res["nih_clean"] = predict(model, imgs)
    for fam in C.FAMILIES:
        for s in C.SEV: res[f"nih_{fam}_{s}"] = predict(model, [C.apply(im, fam, s, n) for im, n in zip(imgs, test["Image Index"])])
    for spec in a.ext:
        name, rest = spec.split("=", 1); csv, d = rest.split(","); df = pd.read_csv(csv)
        res[f"{name}_y"] = df[TR.FIND].values; res[f"{name}_pid"] = df["patient"].values; res[f"{name}_clean"] = predict(model, [load_gray(f"{d}/{n}") for n in df["image"]])
    os.makedirs(a.out, exist_ok=True); np.savez_compressed(f"{a.out}/{meta['name']}.npz", **res, suite_hash=C.suite_hash())
if __name__ == "__main__": main()
