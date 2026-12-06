"""Train ONE Panel A cell from the 224 cache (protocol v0.4; same split/labels as train.py). GPU-side augmentation, in-RAM data.
usage: python train_cached.py --arch densenet121 --pretrain imagenet --aug standard --seed 0 --nih NIH_DIR --cache CACHE_DIR --out OUT [--epochs 8] [--gpu 0]"""
import argparse, os, json, time, hashlib, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score
import train as TR
def affine(x, rot, scale, shift, gen):
    B = x.shape[0]; a = (torch.rand(B, device=x.device, generator=gen) * 2 - 1) * rot * np.pi / 180; s = 1 + (torch.rand(B, device=x.device, generator=gen) * 2 - 1) * scale
    t = (torch.rand(B, 2, device=x.device, generator=gen) * 2 - 1) * shift
    th = torch.stack([torch.stack([torch.cos(a) / s, -torch.sin(a) / s, t[:, 0]], 1), torch.stack([torch.sin(a) / s, torch.cos(a) / s, t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
def augment(x, kind, gen):
    if kind == "standard": return affine(x, 5, 0.0, 0.0, gen)
    x = affine(x, 15, 0.25, 0.08, gen); B = x.shape[0]; c = 1 + (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) * 2 - 1) * .3; b = (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) * 2 - 1) * .3
    return x * c + b
M, S = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def to_in(u8, dev): x = u8.to(dev, non_blocking=True).float().div(255).unsqueeze(1); return x
def norm(x): return (x.repeat(1, 3, 1, 1) - M.to(x.device)) / S.to(x.device)
def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}") for k in ("arch", "pretrain", "aug", "nih", "cache", "out")]; ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--gpu", type=int, default=0); a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; torch.manual_seed(a.seed); np.random.seed(a.seed); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    train, val, test = TR.load_split(a.nih); idx = {n: i for i, n in enumerate(pd.read_csv(f"{a.cache}/nih224_index.csv")["Image Index"])}
    if a.limit: train, val = train[train["Image Index"].isin(idx)].head(a.limit), val[val["Image Index"].isin(idx)].head(a.limit // 5 + 50)
    X = np.load(f"{a.cache}/nih224.npy", mmap_mode="r"); take = lambda d: (torch.from_numpy(np.stack([X[idx[n]] for n in d["Image Index"]])), torch.tensor(d[TR.FIND].values.astype(np.float32)))
    (Xtr, Ytr), (Xva, Yva) = take(train), take(val)
    m = timm.create_model(TR.ARCH[a.arch], pretrained=(a.pretrain == "imagenet"), num_classes=len(TR.FIND)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-4 if a.pretrain == "imagenet" else 3e-4, weight_decay=1e-4); sc = torch.amp.GradScaler(); best = (-1, None); t0 = time.time(); bs = 64
    for ep in range(a.epochs):
        m.train(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        for i in range(0, len(perm) - bs + 1, bs):
            j = perm[i:i + bs]; x = augment(to_in(Xtr[j], dev), a.aug, gen); y = Ytr[j].to(dev)
            with torch.autocast("cuda"): l = F.binary_cross_entropy_with_logits(m(norm(x)), y)
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update()
        m.eval(); P = []
        with torch.no_grad(), torch.autocast("cuda"):
            for i in range(0, len(Xva), 256): P.append(torch.sigmoid(m(norm(to_in(Xva[i:i + 256], dev)))).float().cpu().numpy())
        P = np.concatenate(P); auc = float(np.mean([roc_auc_score(Yva[:, k].numpy(), P[:, k]) for k in range(len(TR.FIND))])); print(ep, "val macro AUROC", round(auc, 4), "elapsed s", round(time.time() - t0), flush=True)
        if auc > best[0]: best = (auc, {k: v.cpu().clone() for k, v in m.state_dict().items()})
    os.makedirs(a.out, exist_ok=True); name = f"{a.arch}_{a.pretrain}_{a.aug}_s{a.seed}"; torch.save(best[1], f"{a.out}/{name}.pt")
    json.dump(dict(name=name, val_auc=best[0], args=vars(a), n_train=len(train), n_val=len(val), n_test=len(test), train_seconds=time.time() - t0, split_hash=hashlib.sha256("".join(sorted(test["Image Index"])).encode()).hexdigest()[:16]), open(f"{a.out}/{name}.json", "w"))
if __name__ == "__main__": main()
