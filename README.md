# Enigma2

A genomic language model for human DNA: it learns to **generate**, **complete** and **analyze** sequences, including truncated, partial and masked ones. Second version of [Enigma](https://github.com/shivendrra/enigma), rebuilt from scratch with an honest evaluation setup and an original architecture.

> Status: early development. Phase 0 (data and evaluation) is done. The tokenizer and model are in progress.

## Goals

- One model for next-base prediction, gap filling (fill-in-the-middle) and recovery of masked or truncated sequence.
- A new architecture that borrows proven ideas (latent attention, pre-norm, SwiGLU, AlphaFold-style recycling and gating) instead of copying an existing model.
- A better tokenizer than fixed k-mers, built on [Biosaic](https://github.com/delveopers/biosaic) (DNA, RNA and protein).
- Start with the human genome, medium context (1-10 kb), and scale context length based on measured results.

## Baseline results (Phase 0)

Scores are in **bits per base** (lower is better; 2.0 is blind guessing). They are measured on held-out chromosomes, with leakage tiers explained above. Any Enigma2 model must beat these.

### Next-base prediction

| Model | test | test_le0.1 | test_clean |
|---|---|---|---|
| Order-10 Markov (counting) | 1.726 | 1.881 | 1.928 |
| Small causal CNN (~0.4M params) | 1.647 | 1.823 | 1.868 |

Windows per tier: `test` 2000, `test_le0.1` 1018, `test_clean` 607. Differences under about 0.01 bpb are within noise.

### Infill tasks (masked bidirectional CNN, `test_clean`)

| Task | bpb | accuracy |
|---|---|---|
| gap of 8 bases | 1.925 | 0.340 |
| gap of 64 bases | 1.946 | 0.327 |
| gap of 256 bases | 1.957 | 0.316 |
| last 25% hidden | 1.969 | 0.304 |
| last 50% hidden | 1.977 | 0.296 |
| 15% random masking | 1.819 | 0.395 |
| 50% random masking | 1.877 | 0.369 |
| 85% random masking | 1.943 | 0.329 |

Accuracy of a guess with no context is about 0.28. This is a first, lightly trained baseline and may improve with longer training.

**Takeaway:** most easy gains on human DNA come from memorizing repeats shared between training and test chromosomes. On clean windows, simple statistics are barely better than guessing, so small, reliable improvements are what matter.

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