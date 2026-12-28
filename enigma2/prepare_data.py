import argparse, gzip, json, os, urllib.request
import ssl, shutil, certifi
import numpy as np
from config import Cfg as cfg

def make_lut():
  lut = np.full(256, 4, dtype=np.uint8)
  for i, ch in enumerate("ACGT"):
    lut[ord(ch)] = i
    lut[ord(ch.lower())] = i | 8
  lut[ord("n")] = 4 | 8
  return lut

def parse_fasta(path, keep, lut):
  opener = gzip.open if path.endswith(".gz") else open
  name, parts = None, []
  with opener(path, "rb") as f:
    for line in f:
      if line.startswith(b">"):
        if name in keep and parts:
          yield name, lut[np.frombuffer(b"".join(parts), dtype=np.uint8)]
        name, parts = line[1:].split()[0].decode(), []
      elif name in keep:
        parts.append(line.rstrip(b"\r\n"))
  if name in keep and parts:
    yield name, lut[np.frombuffer(b"".join(parts), dtype=np.uint8)]

def write_synthetic(path, length=2_000_000, seed=0):
  # random chromosomes with planted forward and reverse-complement leaks, N runs, soft-masked regions
  rng = np.random.default_rng(seed)
  seqs = {c: rng.integers(0, 4, length, dtype=np.uint8) for c in ("chr1", "chr2", "chr20", "chr21")}
  seqs["chr21"][500_000:700_000] = seqs["chr1"][1_000_000:1_200_000]
  seqs["chr20"][100_000:200_000] = (3 - seqs["chr1"][300_000:400_000])[::-1]
  inv = np.zeros(13, dtype=np.uint8)
  inv[:5] = list(b"ACGTN")
  inv[8:13] = list(b"acgtn")
  with open(path, "wb") as f:
    for c, a in seqs.items():
      a[40_000:60_000] |= 8
      a[10_000:12_000] = 4
      f.write(f">{c}\n".encode())
      txt = inv[a].tobytes()
      for i in range(0, len(txt), 60):
        f.write(txt[i:i + 60] + b"\n")

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--fasta", default=None)
  ap.add_argument("--synthetic", action="store_true")
  args = ap.parse_args()
  os.makedirs(os.path.join(cfg.root, "arrays"), exist_ok=True)
  if args.synthetic:
    path = os.path.join(cfg.root, "synthetic.fa")
    write_synthetic(path)
  else:
    path = args.fasta or os.path.join(cfg.root, "hg38.fa.gz")
    if not os.path.exists(path):
      print("downloading", cfg.fasta_url)
      ctx = ssl.create_default_context(cafile=certifi.where())
      with urllib.request.urlopen(cfg.fasta_url, context=ctx) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)
  lut, chroms = make_lut(), {}
  for name, arr in parse_fasta(path, set(cfg.chroms), lut):
    b = arr & 7
    chroms[name] = dict(
      length=int(len(arr)),
      n_frac=float((b == 4).mean()),
      gc=float(np.isin(b, (1, 2)).sum() / max((b < 4).sum(), 1)),
      soft_masked=float((arr >> 3).mean()))
    np.save(os.path.join(cfg.root, "arrays", f"{name}.npy"), arr)
    print(name, chroms[name])
  manifest = {"chroms": chroms, "val": list(cfg.val_chroms), "test": list(cfg.test_chroms)}
  with open(os.path.join(cfg.root, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

if __name__ == "__main__":
  main()