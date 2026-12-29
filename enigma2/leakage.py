import os
import numpy as np
import json, hashlib
from config import Cfg as cfg
from genome import Genome

K = cfg.kmer

def mix(x):
  x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
  x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
  return x ^ (x >> np.uint64(31))

def canon(b):
  # canonical (strand-independent) 2-bit packed K-mers, K=32 fits exactly in uint64

  n = len(b) - K + 1
  fw = np.zeros(n, dtype=np.uint64)
  rc = np.zeros(n, dtype=np.uint64)

  for j in range(K):
    x = b[j:j + n].astype(np.uint64)
    fw = (fw << np.uint64(2)) | x
    rc |= (np.uint64(3) - x) << np.uint64(2 * j)
  return np.minimum(fw, rc)

def sampled_hashes(a, chunk=1 << 24):
  # keeps ~1/64 of K-mers by hash value, skipping any K-mer containing N

  out = []
  for s in range(0, len(a) - K + 1, chunk):
    seg = np.asarray(a[s:s + chunk + K - 1]) & 7
    n = len(seg) - K + 1
    if n <= 0:
      break

    isn = seg == 4
    cs = np.concatenate(([0], np.cumsum(isn, dtype=np.int32)))
    valid = (cs[K:K + n] - cs[:n]) == 0
    h = mix(canon(np.where(isn, 0, seg).astype(np.uint8)))
    out.append(h[valid & ((h & np.uint64(63)) == 0)])

  return np.concatenate(out) if out else np.zeros(0, dtype=np.uint64)

def signature():
  g = Genome("train")
  info = {"k": K, "sub": 64, "chroms": [[n, int(len(a))] for n, a in zip(g.names, g.arrs)]}
  return hashlib.sha1(json.dumps(info, sort_keys=True).encode()).hexdigest()

def build_index(path):
  sig, meta = signature(), path + ".meta"
  if os.path.exists(path) and os.path.exists(meta):
    with open(meta) as f:
      if f.read() == sig:
        return np.load(path)
  print("building train fingerprint index (cache missing or stale)")
  g = Genome("train")
  ref = np.unique(np.concatenate([sampled_hashes(a) for a in g.arrs]))
  np.save(path, ref)
  with open(meta, "w") as f:
    f.write(sig)
  return ref

def in_set(ref, h):
  if len(h) == 0:
    return np.zeros(0, dtype=bool)
  i = np.minimum(np.searchsorted(ref, h), len(ref) - 1)
  return ref[i] == h

def window_leak(ref, w):
  h = sampled_hashes(w)
  return float(in_set(ref, h).mean()) if len(h) else float("nan")

def main():
  ref = build_index(os.path.join(cfg.root, "train_hashes.npy"))
  print(f"train index: {len(ref):,} sampled {K}-mers")

  for split in ("val", "test"):
    g = Genome(split)
    tot = hit = 0
    for a in g.arrs:
      h = sampled_hashes(a)
      tot += len(h)
      hit += int(in_set(ref, h).sum())

    print(f"{split}: {hit / max(tot, 1):.3%} of sampled {K}-mers also occur in train")
    rng = np.random.default_rng(cfg.seed + 1)
    ws, names, starts = [], [], []

    for _ in range(cfg.n_eval):
      w, ci, s = g.sample(rng, cfg.window)
      ws.append(w)
      names.append(g.names[ci])
      starts.append(s)

    W = np.stack(ws)
    leak = np.nan_to_num(np.array([window_leak(ref, w) for w in W]), nan=0.0)
    q = np.quantile(leak, [0.5, 0.9, 0.99])
    print(f"{split}: window leak quantiles 50/90/99% = {q}, windows with any leak = {(leak > 0).mean():.1%}")
    print(f"{split}: windows with leak<=0.1: {(leak <= 0.1).mean():.1%}, leak==0: {(leak == 0).mean():.1%}")
    np.savez(os.path.join(cfg.root, f"eval_{split}.npz"), W=W, leak=leak, chrom=np.array(names), start=np.array(starts))

if __name__ == "__main__":
  main()