# 30 in 30

Implementing 30 influential ML papers in 30 days, from scratch in PyTorch.
Each paper gets its own folder with the paper PDF and a notebook that builds the model piece by piece, trains it, and evaluates it.

## Papers

| Day | Date | Paper | Folder | Result |
|---|---|---|---|---|
| 1 | 2026-12-01 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) | [Attention_is_All_You_Need](Attention_is_All_You_Need/) | Test BLEU **33.41** on Multi30k De→En |
| 2 | 2026-12-02 | [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (Hochreiter & Schmidhuber, 1997) | [LongShortTermMemory](LongShortTermMemory/) | Adding problem learned at T = 20 |
| 3 | 2026-12-03 | [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) (Cho et al., 2014) | [Gated_Recurrence_Unit](Gated_Recurrence_Unit/) | In progress: trained on Multi30k De→En (validation loss 2.611), test BLEU not measured yet |
| 4 | 2026-12-04 | [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019), GPT-2 | [GPT](GPT/) | In progress: GPT-2 small built and checked at initialization (124,439,808 parameters); not trained yet |

## Repository layout

```
30in30/
├── README.md
├── Attention_is_All_You_Need/
│   ├── 1706.03762v7.pdf        # the paper
│   ├── main.ipynb              # implementation, training, evaluation
│   ├── data/                   # Multi30k + trained tokenizer (created by the notebook)
│   └── checkpoints/            # best model checkpoint (created by the notebook)
├── LongShortTermMemory/
│   └── main.ipynb              # 1997 LSTM, adding-problem data, training, evaluation
├── Gated_Recurrence_Unit/
│   ├── main.ipynb              # GRU, RNN encoder–decoder, training on Multi30k
│   └── checkpoints/            # best model checkpoint (created by the notebook)
└── GPT/
    ├── config.py               # GPTConfig: block size, vocabulary, layers, heads, width
    └── gpt2_paper.ipynb        # GPT-2 model, weight tying, GPT-2 initialization, checks
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy datasets tokenizers sacrebleu jupyter transformers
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

---

## Day 3: GRU and the RNN Encoder–Decoder (2014)

The paper that introduced the gated recurrent unit (GRU) and the RNN encoder–decoder: one GRU reads the source sentence into a single fixed-size vector `c`, and a second GRU generates the translation from it. It is trained on the same Multi30k De→En data and tokenizer as Day 1, so the result can be compared directly with the Transformer. **Status: in progress.**

### What's implemented
| Component | Paper section |
|---|---|
| GRU cell written from scratch: reset gate `r`, update gate `z`, candidate `h̃ = tanh(Wx + U(r ⊙ h))`, new state `h = z ⊙ h_prev + (1 − z) ⊙ h̃` | 2.3 |
| Encoder: a GRU over the source embeddings, summary `c = tanh(V h_N)`; padding steps leave the hidden state unchanged | 2.2 |
| Decoder: initial state `h'_0 = tanh(V' c)`; `c` is fed into the GRU at every step; the output layer sees `[h_t, y_{t−1}, c]` | 2.2 |
| Training with teacher forcing and cross-entropy (padding ignored) | 2.2 |

### Checks on the model
On a toy model (vocabulary 20, embedding 6, hidden 8, 1,756 parameters):
- The untrained loss is close to ln(vocabulary) (3.101 against 2.996).
- The decoder only looks backwards: changing target word 3 leaves the predictions for steps 0–2 unchanged.
- The source sentence affects the prediction, so `c` reaches the decoder.
- It memorises 4 random sentence pairs: loss 3.06 → 0.0003 in 300 Adam steps.

### Setup used
| | |
|---|---|
| Dataset | Multi30k De→En (29,000 train / 1,014 validation / 1,000 test pairs), as on Day 1 |
| Tokenizer | Day 1's shared BPE tokenizer, 8,000 tokens (reused, not retrained) |
| Model | Embedding 256, hidden 512, one GRU layer each in encoder and decoder (18.02M parameters) |
| Training | Adam (lr 1e-3), batch size 128, gradient clipping at 1.0, 5 epochs, best validation checkpoint kept |
| Hardware | Apple Silicon GPU (`mps`) |

### Results so far
| Metric | Value |
|---|---|
| Best validation loss (epoch 4 of 5) | 2.611 (perplexity 13.6) |
| Test BLEU | not measured yet |

This validation loss is not comparable to Day 1's 3.142, which included label smoothing. Test BLEU is the comparison to make.

### Differences from the paper
- Multi30k De→En instead of WMT'14 English→French. The paper used the model mainly to score phrase pairs inside a phrase-based translation system; here it translates on its own.
- BPE subwords (8,000 shared) instead of word-level vocabularies.
- Smaller model: hidden size 512 instead of 1,000, embedding 256 instead of 100.
- A plain linear output layer instead of the paper's maxout layer.
- Adam instead of Adadelta.
- PyTorch's default weight initialization instead of the paper's.
- Gradient clipping added.

---

## Day 4: GPT-2 (2019)

GPT-2 is a decoder-only Transformer trained to predict the next token: no encoder and no cross-attention, just a stack of masked self-attention blocks. This day builds the GPT-2 small model and checks it at initialization. **Status: in progress (not trained yet).**

The notebook imports `GPTConfig` from `GPT/config.py` as `GPT.config`, so it is run with the repository root as the working directory.

### What's implemented
| Component | Notes |
|---|---|
| Causal multi-head self-attention | One linear layer for q, k and v; a lower-triangular mask so each token only sees earlier tokens |
| MLP | 4× expansion with the tanh-approximated GELU |
| Pre-norm Transformer block | LayerNorm at the start of each sub-block (`x + attn(ln_1(x))`, `x + mlp(ln_2(x))`), as in GPT-2; Day 1's Transformer normalised after the residual add |
| Full model | Learned token and position embeddings, 12 blocks, a final LayerNorm, and an output head without bias |
| Weight tying | The token embedding and the output head share one 50,257 × 768 matrix |
| GPT-2 initialization | Weights from N(0, 0.02), biases zero; the two projections that write into the residual stream (`attn.c_proj`, `mlp.c_proj`) scaled by 1/√N with N = 2 × n_layer |
| Cross-entropy loss on next-token prediction | Computed when targets are passed |
| Loader for OpenAI's released weights (`from_pretrained`) | Copies the Hugging Face GPT-2 checkpoints into this model, transposing their Conv1D weights; written but not run yet |

### Checks on the model
With the GPT-2 small configuration (12 layers, 12 heads, 768 dimensions, context 1,024, vocabulary 50,257):

| Check | Result |
|---|---|
| Parameter count (weight tying counted once) | **124,439,808**; untied it would be 163,037,184 |
| Initial weight spread (embeddings, `c_attn`, `c_fc`) | std 0.0200 (target 0.02) |
| Initial weight spread (residual projections) | std 0.00408 (target 0.02 / √24 = 0.00408) |
| Loss at initialization on random tokens | 11.172, close to ln(50,257) = 10.825 |

The initial loss sits slightly above ln(vocabulary) because the tied std-0.02 weights make the logits not perfectly flat.

### Differences from the paper
- Only the smallest configuration is built and checked. The paper's Table 2 lists it as 117M parameters; the released configuration counts 124M.
- Not trained: no WebText data, training loop or evaluation yet.
- No dropout layers.
- The residual scaling uses N = 2 × n_layer (attention and MLP each count as one residual layer); the paper only says "the number of residual layers".

Note: This paper was implemented with reference to Andrej Karpathy's video on building GPT-2 from scratch.
