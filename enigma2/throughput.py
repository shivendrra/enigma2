import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from config import Cfg as cfg
from genome import Genome
from torch.nn.attention import sdpa_kernel, SDPBackend

DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

class Block(nn.Module):
  def __init__(self, d, h):
    super().__init__()
    self.h = h
    self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
    self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
    hid = int(8 * d / 3) // 64 * 64
    self.w1, self.w3, self.w2 = nn.Linear(d, hid, bias=False), nn.Linear(d, hid, bias=False), nn.Linear(hid, d, bias=False)

  def forward(self, x):  # bidirectional attention, pre-norm, SwiGLU
    B, L, D = x.shape
    q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
    x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D))
    y = self.n2(x)
    return x + self.w2(F.silu(self.w1(y)) * self.w3(y))

def bench_matmul(n=8192, reps=20):
  a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
  b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
  for _ in range(3):
    a @ b
  torch.cuda.synchronize()
  t = time.time()
  for _ in range(reps):
    a @ b
  torch.cuda.synchronize()
  return 2 * n ** 3 * reps / (time.time() - t) / 1e12

def bench_stack(L, d, layers, heads, tokens, steps=5):
  bs = max(tokens // L, 1)
  model = nn.Sequential(*[Block(d, heads) for _ in range(layers)]).cuda()
  x = torch.randn(bs, L, d, device="cuda")
  torch.cuda.reset_peak_memory_stats()
  try:
    for i in range(steps + 2):
      if i == 2:
        torch.cuda.synchronize()
        t = time.time()
      with torch.autocast("cuda", dtype=DTYPE), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        y = model(x)
      y.float().mean().backward()
    torch.cuda.synchronize()
    dt = (time.time() - t) / steps
    return bs * L / dt, torch.cuda.max_memory_allocated() / 2 ** 30
  except RuntimeError as e:
    print("  failed:", str(e).splitlines()[0][:120])
    return None, None
  finally:
    del model, x
    torch.cuda.empty_cache()

def bench_loader(workers, bs=64, n=100):
  from torch.utils.data import DataLoader
  from dataset import TrainStream
  it = iter(DataLoader(TrainStream("train"), batch_size=bs, num_workers=workers))
  next(it)
  t = time.time()
  for _ in range(n):
    next(it)
  return n * bs * cfg.window / (time.time() - t)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--d", type=int, default=512)
  ap.add_argument("--layers", type=int, default=8)
  ap.add_argument("--heads", type=int, default=8)
  ap.add_argument("--tokens", type=int, default=65536)
  ap.add_argument("--lens", type=int, nargs="+", default=[256, 1024, 2048, 4096, 8192, 16384])
  ap.add_argument("--bpt", type=float, default=4.0, help="bases per token")
  args = ap.parse_args()
  train_bases = Genome("train").total_bases()
  res = {"gpu": torch.cuda.get_device_name(0), "bf16_tflops": bench_matmul(), "stack": {}}
  print(res["gpu"], f"| bf16 matmul {res['bf16_tflops']:.1f} TFLOPs")
  for L in args.lens:
    tps, mem = bench_stack(L, args.d, args.layers, args.heads, args.tokens)
    if tps is None:
      print(f"L={L:6d}: OOM")
      continue
    bps = tps * args.bpt
    hrs = train_bases / bps / 3600
    res["stack"][L] = dict(tokens_per_s=tps, peak_gb=mem, hours_per_epoch=hrs)
    print(f"L={L:6d}: {tps:10,.0f} tok/s | {mem:5.1f} GB | ~{hrs:7.1f} h per epoch of {train_bases / 1e9:.2f}B bases")
  res["loader_bases_per_s"] = bench_loader(workers=4)
  print(f"data loader: {res['loader_bases_per_s']:,.0f} bases/s (needs to exceed model bases/s)")
  with open(os.path.join(cfg.root, "throughput.json"), "w") as f:
    json.dump(res, f, indent=2)

if __name__ == "__main__":
  main()