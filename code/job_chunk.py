"""GPU job: train one architecture chunk (2 pretrain x 2 aug x 3 seeds = 12 models) on 2 GPUs in parallel, then score on cached arrays.
usage: python job_chunk.py ARCH NIH_DIR CACHE_DIR CORR_DIR OPENI_NPY OPENI_CSV OUT_DIR [EPOCHS=3] [LIMIT=0]"""
import sys, os, subprocess, itertools, time, json
arch, nih, cache, corr, onpy, ocsv, out = sys.argv[1:8]; ep = sys.argv[8] if len(sys.argv) > 8 else "3"; lim = sys.argv[9] if len(sys.argv) > 9 else "0"
here = os.path.dirname(os.path.abspath(__file__)); cells = list(itertools.product(["imagenet", "none"], ["standard", "strong"], [0, 1, 2])); t0 = time.time(); os.makedirs(out + "/ckpt", exist_ok=True)
import torch; ng = max(1, torch.cuda.device_count()); procs = []
for g in range(ng):
    cmds = [f"python {here}/train_cached.py --arch {arch} --pretrain {p} --aug {a} --seed {s} --nih {nih} --cache {cache} --out {out}/ckpt --epochs {ep} --limit {lim} --gpu {g}" for i, (p, a, s) in enumerate(cells) if i % ng == g]
    procs.append(subprocess.Popen(" && ".join(cmds), shell=True))
rc = [p.wait() for p in procs]; print("train rc", rc, "train seconds", round(time.time() - t0), flush=True); assert all(r == 0 for r in rc)
if corr == "-": print("train-only done", round(time.time() - t0)); sys.exit(0)   # score later with score_cached.py (needs corrupted arrays)
subprocess.run(f"python {here}/score_cached.py --ckpt {out}/ckpt --corr {corr} --ext openi={onpy}:{ocsv} --out {out}/scores_{arch}.npz --limit {lim}", shell=True, check=True)
json.dump(dict(arch=arch, epochs=ep, seconds=time.time() - t0), open(f"{out}/job_{arch}.json", "w")); print("job done", round(time.time() - t0))
