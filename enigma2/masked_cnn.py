import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from config import Cfg as cfg
from config import MASK_TOKEN
from dataset import TrainStream
from eval_suite import eval_sets, evaluate_infill

CC = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
AMP = torch.bfloat16 if CC >= 8 else torch.float16

class BiCNN(nn.Module):
  def __init__(self, d=128, layers=10, k=3):
    super().__init__()
    self.k = k
    self.dil = [2 ** i for i in range(layers)]
    self.emb = nn.Embedding(6, d)
    self.convs = nn.ModuleList([nn.Conv1d(d, d, k, dilation=r) for r in self.dil])
    self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in self.dil])
    self.head = nn.Conv1d(d, 4, 1)

  def forward(self, x):  # x: [B, L] in 0..5 -> logits [B, L, 4]
    h = self.emb(x).transpose(1, 2)

    for conv, norm, r in zip(self.convs, self.norms, self.dil):
      z = norm(h.transpose(1, 2)).transpose(1, 2)
      p = (self.k - 1) * r // 2
      h = h + F.gelu(conv(F.pad(z, (p, p))))
    return self.head(h).transpose(1, 2)

def sample_mask(B, L):
  m = torch.zeros(B, L, dtype=torch.bool)
  for i in range(B):
    kind = np.random.randint(3)

    if kind == 0:
      n = int(np.random.choice([8, 16, 32, 64, 128, 256]))
      s = np.random.randint(64, L - n - 64)
      m[i, s:s + n] = True
    elif kind == 1: m[i, int(L * (1 - np.random.uniform(0.1, 0.6))):] = True
    else: m[i] = torch.rand(L) < np.random.uniform(0.05, 0.9)
  return m

def train(steps=4000, bs=32, lr=2e-3):
  dev = "cuda" if torch.cuda.is_available() else "cpu"
  model = BiCNN().to(dev)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
  scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda" and AMP == torch.float16)
  dl = iter(DataLoader(TrainStream("train", rc_aug=True), batch_size=bs, num_workers=2))

  for step in range(steps):
    b = next(dl).to(dev).long() & 7
    m = sample_mask(*b.shape).to(dev)
    x = b.clone()
    x[m] = MASK_TOKEN
    tgt = b.clone()
    tgt[~m | (b == 4)] = -100

    with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
      logits = model(x)
    loss = F.cross_entropy(logits.float().reshape(-1, 4), tgt.reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

    if step % 200 == 0:
      print(f"step {step} masked-position loss {loss.item() / np.log(2):.4f} bpb")
  return model

def make_predict(model):
  dev = next(model.parameters()).device
  @torch.no_grad()
  def predict(x):
    model.eval()
    xt = torch.from_numpy(x).to(dev).long()
    return F.log_softmax(model(xt).float(), -1).cpu().numpy()
  return predict

if __name__ == "__main__":
  model = train()
  torch.save(model.state_dict(), f"{cfg.root}/masked_cnn.pt")
  results = {}
  for name, W in eval_sets().items():
    if name == "val": continue
    results[name] = evaluate_infill(make_predict(model), W)
    print(name, {k: (round(v["bpb"], 3), round(v["acc"], 3)) for k, v in results[name].items()})
  with open(f"{cfg.root}/masked_cnn.json", "w") as f:
    json.dump(results, f, indent=2)