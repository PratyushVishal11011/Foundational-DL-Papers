# 30 in 30

Implementing 30 influential ML papers in 30 days, from scratch in PyTorch.
Each paper gets its own folder with the paper PDF and a notebook that builds the model piece by piece, trains it, and evaluates it.

## Papers

| Day | Date | Paper | Folder | Result |
|---|---|---|---|---|
| 1 | 2026-12-01 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) | [Attention_is_All_You_Need](Attention_is_All_You_Need/) | Test BLEU **33.41** on Multi30k De→En |
| 2 | 2026-12-02 | [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (Hochreiter & Schmidhuber, 1997) | [LongShortTermMemory](LongShortTermMemory/) | In progress: adding problem learned at T = 20, not yet at T = 100 |

## Repository layout

```
30in30/
├── README.md
├── Attention_is_All_You_Need/
│   ├── 1706.03762v7.pdf        # the paper
│   ├── main.ipynb              # implementation, training, evaluation
│   ├── data/                   # Multi30k + trained tokenizer (created by the notebook)
│   └── checkpoints/            # best model checkpoint (created by the notebook)
└── LongShortTermMemory/
    └── main.ipynb              # 1997 LSTM, adding-problem data, training, evaluation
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

---

## Day 2: Long Short-Term Memory (1997)

The original LSTM, before the forget gate existed: memory cells with a constant error carousel, input and output gates, and the paper's truncated gradient. It is tested on the paper's adding problem (Experiment 4, §5.4). **Status: in progress.**

### What's implemented
| Component | Paper section |
|---|---|
| Memory cell with a constant error carousel: `s_t = s_{t-1} + i_t · g(net_c)`, no forget gate | 3.2, 4 |
| Input gate and output gate (logistic sigmoid) | 4 |
| Cell input squashing g = 4σ(x) − 2 (range [−2, 2]) and output squashing h = 2σ(x) − 1 (range [−1, 1]) | A.1, eqs. 4–5 |
| Truncated gradient: error flows back in time only through the cell state (`y_prev.detach()`); `truncate=False` gives full BPTT | 4, A.1 |
| Sequence model: the same cell applied at every step, a sigmoid output unit that reads only the memory cells | 5.4 |
| Adding-problem generator (random lengths T to T + T/10, two marked values, target 0.5 + (X1 + X2)/4) | 5.4 |
| Training with SGD on squared error; evaluation with the paper's criterion (\|error\| < 0.04 on 2,560 fresh sequences) | 5.4 |

### Checks on the model
- **Constant error carousel:** with the input gate held closed, the cell state is unchanged after 100 steps of random input.
- **No forget gate:** with the gates open, the cell state keeps growing (\|s\| 0.31 → 19.9 over 50 steps).
- **Truncation:** forward predictions are identical with and without it. On a 100-step sequence, the gradient reaching early steps does not shrink with distance when truncated, and the last step's gradient is the same in both modes.

### Setup used
| | |
|---|---|
| Model | 2 inputs, 4 memory cells, 1 output unit (89 parameters) |
| Training | SGD, learning rate 0.5, batch size 32, a fresh random batch every step |
| Evaluation | Every 500 steps on 2,560 fresh sequences; stop at ≥ 99% correct |
| Hardware | CPU (the model is tiny and strictly sequential) |

### Results so far
| T (minimal length) | Minimal lag | Result |
|---|---|---|
| 20 | 10 | Learning: validation MSE 0.0325 → 0.0011, **78.9%** correct at step 6,500 |
| 100 | 50 | Not solved yet: stuck at the baseline (validation MSE ≈ 0.039, ~15% correct) after 12,500 steps |

For reference, always predicting 0.5 gets about 15% correct (MSE ≈ 0.042). The paper reports T = 100 solved after 74,000 training sequences on average, with 1 wrong prediction out of 2,560 (Table 7).

### Differences from the paper
- Each of the 4 memory cells has its own input and output gate (4 blocks of size 1). The paper uses 2 blocks of size 2 and notes that size 1 also works.
- Gates and cells receive the current input and the previous cell outputs, but not the previous gate activations (89 weights against the paper's 93).
- Mini-batches of 32 instead of online learning (one sequence per update).
- Training stops at ≥ 99% correct on fresh sequences, instead of the paper's rule (average training error below 0.01 and the last 2,000 training sequences all correct).
- The truncated gradient is computed with autograd and `.detach()`, not with the paper's RTRL-style update equations.
