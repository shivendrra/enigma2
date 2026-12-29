# Enigma2

A genomic language model for human DNA: it learns to **generate**, **complete** and **analyze** sequences, including truncated, partial and masked ones. Second version of [Enigma](https://github.com/shivendrra/enigma), rebuilt from scratch with an honest evaluation setup and an original architecture.

> Status: early development. Phase 0 (data and evaluation) is done. The tokenizer and model are in progress.

## Goals

- One model for next-base prediction, gap filling (fill-in-the-middle) and recovery of masked or truncated sequence.
- A new architecture that borrows proven ideas (latent attention, pre-norm, SwiGLU, AlphaFold-style recycling and gating) instead of copying an existing model.
- A better tokenizer than fixed k-mers, built on [Biosaic](https://github.com/delveopers/biosaic) (DNA, RNA and protein).
- Start with the human genome, medium context (1-10 kb), and scale context length based on measured results.

## How we evaluate

Genomes are full of repeats, so naive scores are misleading. Enigma2 uses:

- **Chromosome-level splits:** train on most chromosomes, tune on chr20, test on chr21 and chr22.
- **Leakage tiers:** every test window is scored by how much of it also appears in training, giving `test`, `test_le0.1` and `test_clean`. Headline results use `test_clean`.
- **One metric:** bits per base, so any tokenizer or model can be compared fairly.
- **Eight infill tasks:** short, medium and long gaps, truncated endings, and random masking.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 0 | Data pipeline, leakage detection, baselines (Markov, CNN), infill baseline, throughput | Done |
| 1 | Tokenizer comparison: single-base, k-mer, BPE-style merges, learned patching | Planned |
| 2 | Core model and training objective: causal vs fill-in-the-middle vs masked diffusion | Planned |
| 3 | AlphaFold-inspired ablations: recycling, gating, pooled pair bias, reverse-complement handling | Planned |
| 4 | Context scaling: 1k, 4k and 10k tokens, with hybrid layers if attention gets too costly | Planned |
| 5 | Scale-up, scaling curve and downstream tests | Planned |

## Quick start

```bash
  python prepare_data.py       # downloads hg38 and builds per-chromosome arrays
  python leakage.py            # fingerprints train, scores val/test windows
  python baselines.py          # Markov baselines and infill floors
  python cnn_baseline.py       # small causal CNN baseline (GPU)
  python masked_cnn.py         # bidirectional masked CNN, infill baseline (GPU)
  python throughput.py         # measures training speed on your GPU
```

Add `--synthetic` to `prepare_data.py` for a minute-long smoke test on fake data with planted leaks.

## Repository layout

- `config.py`: paths, splits, window length and special tokens.
- `prepare_data.py`, `genome.py`, `dataset.py`: data preparation, access and the training stream.
- `leakage.py`: train/test overlap detection and fixed evaluation windows.
- `eval_suite.py`: shared metrics and the infill task suite.
- `baselines.py`, `cnn_baseline.py`, `masked_cnn.py`: reference scores to beat.
- `throughput.py`: hardware benchmark.

## Data

Phase 0 uses the human reference genome (hg38) from [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/), with repeat (soft-mask) information kept as a feature. The older NCBI pipeline is available in [EnigmaDataset](https://github.com/delveopers/EnigmaDataset), with pre-fetched data on [Hugging Face](https://huggingface.co/datasets/shivendrra/EnigmaDataset).

## Contributing

1. Fork the repository.

2. Create a feature branch:

  ```bash
  git checkout -b feature-name
  ```

3. Commit your changes:

  ```bash
  git commit -m "Add feature"
  ```

4. Push to the branch:

  ```bash
  git push origin feature-name
  ```

5. Create a pull request.

## License

This project is licensed under the Apache 2 License. See the [LICENSE](LICENSE) file for details.