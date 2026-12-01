# 30 in 30

Implementing 30 influential ML papers in 30 days, from scratch in PyTorch.
Each paper gets its own folder with the paper PDF and a notebook that builds the model piece by piece, trains it, and evaluates it.

## Papers

| Day | Date | Paper | Folder | Result |
|---|---|---|---|---|
| 1 | 2026-12-01 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) | [Attention_is_All_You_Need](Attention_is_All_You_Need/) | Test BLEU **33.41** on Multi30k De→En |

## Repository layout

```
30in30/
├── README.md
└── Attention_is_All_You_Need/
    ├── 1706.03762v7.pdf        # the paper
    ├── main.ipynb              # implementation, training, evaluation
    ├── data/                   # Multi30k + trained tokenizer (created by the notebook)
    └── checkpoints/            # best model checkpoint (created by the notebook)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy datasets tokenizers sacrebleu jupyter
```

Training runs on Apple Silicon (`mps`), CUDA, or CPU.

---

## Day 1: Attention Is All You Need

An encoder–decoder Transformer built from the individual components, trained for German→English translation.

### What's implemented
| Component | Paper section |
|---|---|
| Token embeddings scaled by √d_model | 3.4 |
| Sinusoidal positional encoding | 3.5 |
| Scaled dot-product attention with masking | 3.2.1 |
| Multi-head attention | 3.2.2 |
| Position-wise feed-forward network | 3.3 |
| Residual connections + LayerNorm (post-norm), custom LayerNorm | 3.1 |
| Encoder and decoder stacks, output projection | 3.1 |
| Padding mask and causal (look-ahead) mask | 3.2.3 |
| Label-smoothed cross-entropy (ε = 0.1) | 5.4 |
| Adam (β₁ = 0.9, β₂ = 0.98, ε = 1e-9) with the warmup learning-rate schedule | 5.3 |
| Greedy autoregressive decoding | — |
| BLEU evaluation with `sacrebleu` | 6.1 |

### Setup used
| | |
|---|---|
| Dataset | Multi30k De→En (29,000 train / 1,014 validation / 1,000 test pairs) |
| Tokenizer | Shared BPE, 8,000 tokens (Hugging Face `tokenizers`, Metaspace) |
| Model | d_model 256, 8 heads, d_ff 1024, 3 encoder + 3 decoder layers, dropout 0.1 (11.68M parameters) |
| Training | Batch size 128, 10 epochs (2,270 steps), warmup 4,000 steps, gradient clipping at 1.0 |
| Hardware | Apple Silicon GPU (`mps`), about 75 s per epoch |

### Results
| Metric | Value |
|---|---|
| Best validation loss (epoch 10) | 3.142 |
| Test BLEU (greedy decoding) | **33.41** |

```
BLEU = 33.41 66.4/41.6/26.9/17.8 (BP = 0.985 ratio = 0.985 hyp_len = 12757 ref_len = 12955)
```

This score is not comparable to the paper's 27.3 BLEU, which is for WMT14 English→German (a much larger and harder task) and was computed on tokenized text.

### Differences from the paper
- Smaller model (256 / 3 layers instead of 512 / 6) to suit a small dataset and a laptop GPU.
- Multi30k instead of WMT14.
- Greedy decoding instead of beam search (beam size 4, length penalty 0.6).
- Embedding and output-projection weights are not shared.
- Gradient clipping added as a safety measure.
- Batches are fixed-size by sentence count, not grouped by length to ~25k tokens.

### Possible improvements
- Train longer: with warmup at 4,000 steps, the learning rate was still rising when training stopped at step 2,270.
- Beam search.
- Weight tying between the embeddings and the output projection.
- Length-bucketed batching for faster epochs.
