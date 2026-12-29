from dataclasses import dataclass

N_TOKEN = 4
MASK_TOKEN = 5

@dataclass
class Cfg:
  root: str = "./enigma2_data"
  fasta_url: str = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
  chroms: tuple = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
  val_chroms: tuple = ("chr20",)
  test_chroms: tuple = ("chr21", "chr22")
  window: int = 2048
  max_n_frac: float = 0.05
  n_eval: int = 2000
  kmer: int = 32
  seed: int = 1400

cfg = Cfg()