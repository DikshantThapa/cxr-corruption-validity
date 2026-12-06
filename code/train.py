"""Train ONE Panel A cell on NIH-train. usage: python train.py --arch densenet121 --pretrain imagenet --aug standard --seed 0 --nih /kaggle/input/nih-chest-xrays --out /kaggle/working/ckpt
Assumes Kaggle 'NIH Chest X-rays' layout: Data_Entry_2017.csv + images_*/images/*.png, train_val_list.txt / test_list.txt (official patient-level split).
Split (frozen): train/val carved from train_val_list by PATIENT id (90/10, seed 9); test = official test_list. Labels: Cardiomegaly, Effusion (frontal PA/AP). Not run yet; no data touched."""
import argparse, os, json, hashlib, numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
FIND = ["Cardiomegaly", "Effusion"]; ARCH = {"densenet121": "densenet121", "resnet50": "resnet50", "convnext_tiny": "convnext_tiny", "vit_small": "vit_small_patch16_224"}
def load_split(nih):
    df = pd.read_csv(f"{nih}/Data_Entry_2017.csv"); df["pid"] = df["Patient ID"]
    for f in FIND: df[f] = df["Finding Labels"].str.contains(f).astype(np.float32)
    tv = set(open(f"{nih}/train_val_list.txt").read().split()); te = set(open(f"{nih}/test_list.txt").read().split())
    trv = df[df["Image Index"].isin(tv)]; test = df[df["Image Index"].isin(te)]
    pids = np.sort(trv.pid.unique()); rng = np.random.default_rng(9); rng.shuffle(pids); val_p = set(pids[:int(.1 * len(pids))])
    train = trv[~trv.pid.isin(val_p)]; val = trv[trv.pid.isin(val_p)]
    assert not (set(train.pid) & set(val.pid)) and not (set(trv.pid) & set(test.pid)), "patient leakage"
    return train, val, test
class DS(torch.utils.data.Dataset):
    def __init__(s, df, root, tf): s.df, s.root, s.tf = df.reset_index(drop=True), root, tf
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]; im = Image.open(s.path(r["Image Index"])).convert("L"); return s.tf(im), torch.tensor(r[FIND].values.astype(np.float32))
    def path(s, n): return s.root[n]
def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}") for k in ("arch", "pretrain", "aug", "nih", "out")]; ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=8); a = ap.parse_args()
    import torchvision.transforms as T; torch.manual_seed(a.seed); np.random.seed(a.seed)
    train, val, test = load_split(a.nih)
    paths = {os.path.basename(p): p for p in __import__("glob").glob(f"{a.nih}/images_*/images/*.png")}
    base = [T.Resize((224, 224)), T.Grayscale(3)]
    aug = [T.RandomRotation(5)] if a.aug == "standard" else [T.RandomResizedCrop(224, scale=(.6, 1)), T.RandomRotation(15), T.ColorJitter(.3, .3)]
    norm = [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])]
    ttr, tev = T.Compose(base + aug + norm), T.Compose(base + norm)
    m = timm.create_model(ARCH[a.arch], pretrained=(a.pretrain == "imagenet"), num_classes=len(FIND)).cuda()
    dl = lambda d, tf, sh: torch.utils.data.DataLoader(type("D", (DS,), {"path": lambda s, n: paths[n]})(d, paths, tf), batch_size=64, shuffle=sh, num_workers=4)
    opt = torch.optim.AdamW(m.parameters(), 1e-4 if a.pretrain == "imagenet" else 3e-4, weight_decay=1e-4); sc = torch.cuda.amp.GradScaler(); best = (-1, None)
    from sklearn.metrics import roc_auc_score
    for ep in range(a.epochs):
        m.train()
        for x, y in dl(train, ttr, True):
            with torch.autocast("cuda"): l = nn.functional.binary_cross_entropy_with_logits(m(x.cuda()), y.cuda())
            opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update()
        m.eval(); P, Y = [], []
        with torch.no_grad():
            for x, y in dl(val, tev, False): P.append(torch.sigmoid(m(x.cuda())).cpu().numpy()); Y.append(y.numpy())
        P, Y = np.concatenate(P), np.concatenate(Y); auc = np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(len(FIND))]); print(ep, "val macro AUROC", round(auc, 4))
        if auc > best[0]: best = (auc, {k: v.cpu().clone() for k, v in m.state_dict().items()})
    os.makedirs(a.out, exist_ok=True); name = f"{a.arch}_{a.pretrain}_{a.aug}_s{a.seed}"; torch.save(best[1], f"{a.out}/{name}.pt")
    json.dump(dict(name=name, val_auc=best[0], args=vars(a), n_train=len(train), n_val=len(val), n_test=len(test), split_hash=hashlib.sha256("".join(sorted(test["Image Index"])).encode()).hexdigest()[:16]), open(f"{a.out}/{name}.json", "w"))
if __name__ == "__main__": main()
