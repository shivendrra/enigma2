import os
import numpy as np
from config import Cfg as cfg
from config import MASK_TOKEN

TIERS = {"val": ("val", None), "test": ("test", None), "test_le0.1": ("test", 0.1), "test_clean": ("test", 0.0)}

def eval_sets():
  out = {}
  for name, (split, max_leak) in TIERS.items():
    W, _ = load_eval(split, max_leak)
    print(f"{name}: {len(W)} windows")
    out[name] = W
  return out

def load_eval(split, max_leak=None):
  z = np.load(os.path.join(cfg.root, f"eval_{split}.npz"))
  W, leak = z["W"], z["leak"]
  if max_leak is not None:
    keep = leak <= max_leak
    W, leak = W[keep], leak[keep]
  return W, leak

def summarize(nll_bits, ok, rep):
  out = {}
  for name, sel in (("all", ok), ("repeat", ok & rep), ("unique", ok & ~rep)):
    out[f"bpb_{name}"] = float(nll_bits[sel].mean()) if sel.any() else float("nan")
  return out

def make_mask(kind, param, L, rng):
  m = np.zeros(L, dtype=bool)

  if kind == "span":
    s = int(rng.integers(64, L - param - 64))
    m[s:s + param] = True
  elif kind == "suffix": m[int(L * (1 - param)):] = True
  elif kind == "random": m = rng.random(L) < param

  return m

TASKS = [("span", 8), ("span", 64), ("span", 256), ("suffix", 0.25), ("suffix", 0.5), ("random", 0.15), ("random", 0.5), ("random", 0.85)]

def evaluate_infill(predict_fn, W, tasks=TASKS, seed=None, bs=32):
  # predict_fn(x: uint8 [B, L], bases 0-3, N=4, masked=5) -> natural-log probs [B, L, 4]

  rng = np.random.default_rng(cfg.seed if seed is None else seed)
  b = W & 7
  res = {}

  for kind, param in tasks:
    M = np.stack([make_mask(kind, param, W.shape[1], rng) for _ in range(len(W))])
    nll, acc = [], []

    for i in range(0, len(W), bs):
      m, tgt = M[i:i + bs], b[i:i + bs]
      x = tgt.copy()
      x[m] = MASK_TOKEN
      logp = predict_fn(x)
      sel = m & (tgt < 4)
      lp = np.take_along_axis(logp, np.minimum(tgt, 3)[..., None].astype(np.int64), -1)[..., 0]
      nll.append(-lp[sel] / np.log(2))
      acc.append((logp.argmax(-1) == tgt)[sel])
    res[f"{kind}_{param}"] = {"bpb": float(np.concatenate(nll).mean()), "acc": float(np.concatenate(acc).mean())}
  return res

def uniform_predict(x):
  return np.full(x.shape + (4,), -np.log(4), dtype=np.float32)

def composition_predict(freqs):
  lp = np.log(np.asarray(freqs, dtype=np.float32))
  return lambda x: np.broadcast_to(lp, x.shape + (4,))