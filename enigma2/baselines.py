import argparse, json, os
import numpy as np
from config import Cfg as cfg
from genome import Genome
from eval_suite import load_eval, summarize, evaluate_infill, uniform_predict, composition_predict

def count_markov(arrs, order, chunk=1 << 24):
  V = 4 ** order
  counts = np.zeros(V * 4, dtype=np.int64)
  for a in arrs:
    for s in range(0, len(a) - order, chunk):
      seg = np.asarray(a[s:s + chunk + order]) & 7
      n = len(seg) - order
      if n <= 0:
        break
      
      isn = seg == 4
      cs = np.concatenate(([0], np.cumsum(isn, dtype=np.int32)))
      ok = (cs[order + 1:order + 1 + n] - cs[:n]) == 0
      bc = np.minimum(seg, 3).astype(np.int64)
      idx = np.zeros(n, dtype=np.int64)
      
      for j in range(order):
        idx = idx * 4 + bc[j:j + n]
      idx = idx * 4 + bc[order:order + n]
      counts += np.bincount(idx[ok], minlength=V * 4)
  return counts.reshape(V, 4)

def score_markov(probs, order, W, skip):
  b = (W & 7).astype(np.int64)
  rep = (W >> 3).astype(bool)[:, skip:]
  isn = b == 4
  bc = np.minimum(b, 3)
  N, L = b.shape
  ok = ~isn[:, skip:]
  idx = np.zeros((N, L - skip), dtype=np.int64)

  for j in range(order):
    sl = slice(skip - order + j, L - order + j)
    idx = idx * 4 + bc[:, sl]
    ok = ok & ~isn[:, sl]
  lp = np.log2(probs[idx, bc[:, skip:]])
  return summarize(-lp, ok, rep)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--orders", type=int, nargs="+", default=[0, 2, 4, 8, 10])
  args = ap.parse_args()
  g = Genome("train")
  sets = {"val": load_eval("val")[0], "test": load_eval("test")[0], "test_clean": load_eval("test", max_leak=0.0)[0]}
  skip = max(max(args.orders), 1)
  results = {}
  comp = count_markov(g.arrs, 0)[0].astype(np.float64)
  comp = comp / comp.sum()
  print("train composition ACGT:", np.round(comp, 4))

  for order in args.orders:
    counts = count_markov(g.arrs, order)
    probs = (counts + 0.1) / (counts.sum(1, keepdims=True) + 0.4)
    for name, W in sets.items():
      r = score_markov(probs, order, W, skip)
      results[f"order{order}_{name}"] = r
      print(f"order {order:2d} | {name:10s} | " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))

  print("uniform floor: 2.0000 bpb")
  for nm, fn in (("uniform", uniform_predict), ("composition", composition_predict(comp))):
    r = evaluate_infill(fn, sets["test"])
    results[f"infill_{nm}"] = r
    print(f"infill floor [{nm}]:", {k: round(v["acc"], 3) for k, v in r.items()})

  with open(os.path.join(cfg.root, "baselines.json"), "w") as f:
    json.dump(results, f, indent=2)

if __name__ == "__main__":
  main()