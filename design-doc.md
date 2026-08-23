# My own implementation of nanoGPT
## Scope

I am building a decoder-only transformer with scaled self-attention. Completely from memory and guiding questions from Claude. No HF, no pre-implemented attention from pytorch. Almost everything done from scratch.

Includes only the OG transformer from the 2017 paper, no KV cache, not RoPE or anything like that. Postponed for v2+

## Architecture spec

1. Tokenizer (in my case it will just take in a character and spit out an integer)
2. Learnable nn.Embedding for the tokens themselves of shape (dictionary_size, embed_dim)
3. Learnable positional encodings (nn.Embedding) of shape (context_length, embed_dim) that get broadcast added to the batch before the attention block
4. Layer norm before each attention block to make sure that the scale of activations at each block is roughly the same. This is not guaranteed because of 1) residual connections which make the batches grow larger and larger and; 2) attention itself which sometimes gives roughly uniformly distributed vectors and sometimes very peaked ones. Layer norm takes in a shape (batch_size, context_length, embed_dim) and outputs the same shape, since it's a vector-wise operation
5. Learnable Q, K, V (nn.Linear) of shape (embed_dim, head_dim)
6. Compute Q @ K^T. Shapes: (batch_size, n_heads, context_length, head_dim) @ (batch_size, n_heads, head_dim, context_length) -> (batch_size, n_heads, context_length, context_length)
7. Divide by sqrt(head_dim) to prevent softmax from collapsing into ordinary max
8. Mask the upper triangular part of the tensor with -inf to zero them out after the softmax
9. Softmax of the masked tensor multipled by V. Shape: (batch_size, n_heads, context_length, context_length) @ (batch_size, n_heads, context_length, head_dim) -> (batch_size, n_heads, context_length, head_dim)
10. Stack each head of self-attention into a tensor of shape (batch_size, context_length, embed_dim) Pass it through a linear layer of shape (embed_dim, embed_dim) to get summarized embedding
11. Residual connection back into the initial x for gradient flow: x = x + Attention(LN(X))
12 Add a layer norm after attention since it may change the distribution of x
13. Project upwards into 4 * embed_din for a richer representation, add a ReLU not to collapse into a single matrix and then project downward back into embed_dim. Shape: (batch_size, context_length, embed_dim) -> (batch_size, context_length, 4 * embed_dim) -> (batch_size, context_length, embed_dim)
14. Another residual connection x = x + FFN(LN(X)) (the LN is the layer norm of step 9)
15. Repeat N times
16. Add a language modelling head
17. Calculate the loss with cross-entropy
18. Train with AdamW

## Data

The dataset used is Tiny Shakespear by Karpathy from GH: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt 

## Experiment Log

### Run 1 — small config, baseline (2026-08-22)
- Config: embed_dim=16, n_blocks=2, context_length=16, batch_size=256, lr=3e-4, epochs=5
- Result: train loss 2.08, val loss 2.14 — converged smoothly, no overfitting
- Notes: batch_size=4 initially made this impractically slow (400k+ steps/epoch);
  batch_size=256 fixed it (3921 steps/epoch)

### Run 2 — large config, overfit (2026-08-22)
- Config: embed_dim=512, n_blocks=4, context_length=128, batch_size=256, lr=3e-4
- Result: train loss 0.38 (still dropping) / val loss 2.32 (diverging) after <1 epoch
- Diagnosis: model capacity too large relative to corpus size + no regularization
  → straightforward overfitting/memorization, not a bug
- Next steps: add dropout, reconsider epoch count / early stopping, retry