import logging

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.WARN
)

import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self, embed_dim, head_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.Q = nn.Linear(embed_dim, head_dim)
        self.K = nn.Linear(embed_dim, head_dim)
        self.V = nn.Linear(embed_dim, head_dim)

    def forward(self, seq):
        # must be (context_length, embed_dim)
        logging.debug('Attention got a sequence of shape %s', seq.shape)
        q = self.Q(seq)  # (context_length, head_dim)
        k = self.K(seq)  # (context_length, head_dim)
        v = self.V(seq)  # (context_length, head_dim)
        scaledown_factor = self.head_dim ** (-0.5)
        affinity_tensor = q @ k.transpose(-2, -1) * scaledown_factor # (context_length, context_length)
        logging.debug('Affinity tensor shape: %s', affinity_tensor.shape)
        causal_mask = torch.ones_like(affinity_tensor).triu(diagonal=1).bool()
        affinity_tensor = torch.masked_fill(affinity_tensor, causal_mask, -float('inf'))
        out = torch.softmax(affinity_tensor, dim=-1) @ v  # (context_length, head_dim)
        logging.debug('Output tensor shape: %s', out.shape)
        return out 

class FFN(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)  # initial LN
        # both embed_dim, single head for now
        self.attn = Attention(embed_dim, embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)  # after attention
        self.ffn = FFN(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # layernorm1 + attention + residual connection
        x = x + self.ffn(self.ln2(x))  # layernorm2 + ffn + residual connection
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, context_length, embed_dim, n_blocks):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        context_indices = torch.arange(context_length)
        self.register_buffer('context_idx', context_indices)
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(context_length, embed_dim)
        self.blocks = nn.ModuleList([Block(embed_dim) for _ in range(n_blocks)])
        self.lm = nn.Linear(embed_dim, vocab_size)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, batch):
        logging.debug('GPT forward batch shape: %s', batch.shape)  # (batch_size, context_length)
        pos_embeddings = self.pos_embed(self.context_idx[:batch.shape[-1]]) # (context_length, embed_dim)
        tok_embeddings = self.token_embed(batch) # (batch_size, context_length, embed_dim)
        x = pos_embeddings + tok_embeddings
        for block in self.blocks:
            x = block(x)
        return self.lm(self.ln(x))