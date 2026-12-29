import json, os
import numpy as np
from config import cfg

def revcomp(w):
  b, c = w & 7, w & 8
  b = np.where(b < 4, 3 - b.astype(np.int16), b).astype(np.uint8)
  return (b | c)[::-1].copy()

class Genome:
  def __init__(self, split):
    with open(os.path.join(cfg.root, "manifest.json")) as f:
      m = json.load(f)
    held = set(m["val"]) | set(m["test"])
    pick = {"train": [c for c in m["chroms"] if c not in held], "val": m["val"], "test": m["test"]}[split]
    self.names = [c for c in pick if c in m["chroms"]]
    self.arrs = [np.load(os.path.join(cfg.root, "arrays", f"{c}.npy"), mmap_mode="r") for c in self.names]
    lens = np.array([len(a) for a in self.arrs], dtype=np.float64)
    self.p = lens / lens.sum()

  def total_bases(self):
    return int(sum(len(a) for a in self.arrs))

  def sample(self, rng, L, max_n_frac=None):
    max_n_frac = cfg.max_n_frac if max_n_frac is None else max_n_frac
    for _ in range(200):
      ci = int(rng.choice(len(self.arrs), p=self.p))
      s = int(rng.integers(0, len(self.arrs[ci]) - L))
      w = np.array(self.arrs[ci][s:s + L])
      if ((w & 7) == 4).mean() <= max_n_frac:
        return w, ci, s
    raise RuntimeError("could not find a clean window")