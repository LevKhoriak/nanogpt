import logging

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.WARN
)

import torch
from torch import nn

NEWLINE_TOKEN = 38

class MHA(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout_rate):
        super().__init__()
        assert (embed_dim % n_heads == 0), (
            'n_heads must divide embed_dim '
            f'(currently set to {n_heads} and {embed_dim})'
        )
        self.attn_blocks = nn.ModuleList(
            [Attention(embed_dim, embed_dim // n_heads, dropout_rate) for _ in range(n_heads)]
        )
        self.lin = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        out = torch.cat(
            [attn(x) for attn in self.attn_blocks],
            dim=-1
        )
        return self.lin(out)

class Attention(nn.Module):
    def __init__(self, embed_dim, head_dim, dropout_rate):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.Q = nn.Linear(embed_dim, head_dim)
        self.K = nn.Linear(embed_dim, head_dim)
        self.dropout = nn.Dropout(dropout_rate)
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
        out = self.dropout(
            torch.softmax(
                affinity_tensor,
                dim=-1
            )
        ) @ v  # (context_length, head_dim)
        logging.debug('Output tensor shape: %s', out.shape)
        return out 

class FFN(nn.Module):
    def __init__(self, embed_dim, dropout_rate):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout_rate):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)  # initial LN
        self.attn = MHA(embed_dim, n_heads, dropout_rate)
        self.ln2 = nn.LayerNorm(embed_dim)  # after attention
        self.ffn = FFN(embed_dim, dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))  # layernorm1 + attention + residual connection
        x = x + self.dropout(self.ffn(self.ln2(x)))  # layernorm2 + ffn + residual connection
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, context_length, embed_dim, n_blocks, n_heads, dropout_rate):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        context_indices = torch.arange(context_length)
        self.register_buffer('context_idx', context_indices)
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(context_length, embed_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.blocks = nn.ModuleList([Block(embed_dim, n_heads, dropout_rate) for _ in range(n_blocks)])
        self.lm = nn.Linear(embed_dim, vocab_size)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, batch):
        logging.debug('GPT forward batch shape: %s', batch.shape)  # (batch_size, context_length)
        pos_embeddings = self.pos_embed(self.context_idx[:batch.shape[-1]]) # (context_length, embed_dim)
        tok_embeddings = self.token_embed(batch) # (batch_size, context_length, embed_dim)
        x = self.dropout(pos_embeddings + tok_embeddings)
        for block in self.blocks:
            x = block(x)
        return self.lm(self.ln(x))

    def generate(self, n_tokens, start=NEWLINE_TOKEN):
        self.eval()
        result = []
        with torch.no_grad():
            model_device = self.pos_embed.weight.device
            context_window = torch.tensor([start], device=model_device)
            for _ in range(n_tokens):
                if len(context_window) > self.context_length:
                    context_window = context_window[1:]
                weights = torch.softmax(self(context_window)[-1], dim=-1)
                next_token = torch.multinomial(weights, 1).reshape(-1)
                result.append(next_token)
                context_window = torch.cat([context_window, next_token])
        self.train()
        return result