import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from config import Cfg as cfg
from dataset import TrainStream
from eval_suite import load_eval, summarize

class CausalCNN(nn.Module):
  def __init__(self, d=128, layers=8, k=3):
    super().__init__()
    self.k = k
    self.dil = [2 ** i for i in range(layers)]
    self.emb = nn.Embedding(5, d)
    self.convs = nn.ModuleList([nn.Conv1d(d, d, k, dilation=r) for r in self.dil])
    self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in self.dil])
    self.head = nn.Conv1d(d, 4, 1)

  def forward(self, x):  # x: [B, L] in 0..4 -> logits [B, L, 4]; logits[t] predicts x[t + 1]
    h = self.emb(x).transpose(1, 2)
    for conv, norm, r in zip(self.convs, self.norms, self.dil):
      z = norm(h.transpose(1, 2)).transpose(1, 2)
      h = h + F.gelu(conv(F.pad(z, ((self.k - 1) * r, 0))))
    return self.head(h).transpose(1, 2)

def train(steps=3000, bs=32, lr=2e-3):
  dev = "cuda" if torch.cuda.is_available() else "cpu"
  model = CausalCNN().to(dev)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
  dl = iter(DataLoader(TrainStream("train", rc_aug=True), batch_size=bs, num_workers=2))

  for step in range(steps):
    b = next(dl).to(dev).long() & 7
    tgt = b[:, 1:].clone()
    tgt[tgt == 4] = -100
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
      logits = model(b)[:, :-1]
    loss = F.cross_entropy(logits.float().reshape(-1, 4), tgt.reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 200 == 0:
      print(f"step {step} train {loss.item() / np.log(2):.4f} bpb")
  return model

@torch.no_grad()
def evaluate(model, W, skip=64, bs=64):
  model.eval()
  dev = next(model.parameters()).device
  nll, ok, rep = [], [], []

  for i in range(0, len(W), bs):
    w = torch.from_numpy(W[i:i + bs]).to(dev).long()
    b = w & 7
    logp = F.log_softmax(model(b)[:, :-1].float(), -1)
    tgt = b[:, 1:]
    lp = logp.gather(-1, tgt.clamp(max=3).unsqueeze(-1)).squeeze(-1)
    nll.append((-lp / np.log(2))[:, skip - 1:].cpu().numpy())
    ok.append((tgt != 4)[:, skip - 1:].cpu().numpy())
    rep.append((w >> 3)[:, skip:].bool().cpu().numpy())
  return summarize(np.concatenate(nll), np.concatenate(ok), np.concatenate(rep))

if __name__ == "__main__":
  model = train()
  torch.save(model.state_dict(), f"{cfg.root}/cnn_baseline.pt")
  for name, W in (("val", load_eval("val")[0]), ("test", load_eval("test")[0]), ("test_clean", load_eval("test", max_leak=0.0)[0])):
    print(name, evaluate(model, W))