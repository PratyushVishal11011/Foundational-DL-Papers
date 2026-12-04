from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 1024 #max sequence length
    vocab_size: int = 50257 #number of tokens: 50000 BPE merges + 256 byte tokens + 1 EOS token
    n_layer: int = 24 #Number of Layers
    n_head: int = 16 #Number of Heads
    n_embd: int = 1024 #Embedding Dimension

