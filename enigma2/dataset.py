import numpy as np, torch
from torch.utils.data import IterableDataset
from config import Cfg as cfg
from genome import Genome, revcomp

class TrainStream(IterableDataset):
  # yields uint8 windows [L]; base = x & 7, soft-mask flag = x >> 3
  def __init__(self, split="train", L=None, rc_aug=True, seed=None):
    self.split, self.L, self.rc_aug = split, L or cfg.window, rc_aug
    self.seed = cfg.seed if seed is None else seed

  def __iter__(self):
    info = torch.utils.data.get_worker_info()
    wid = 0 if info is None else info.id
    rng = np.random.default_rng([self.seed, wid])
    g = Genome(self.split)
    while True:
      w, _, _ = g.sample(rng, self.L)
      if self.rc_aug and rng.random() < 0.5:
        w = revcomp(w)
      yield torch.from_numpy(w)