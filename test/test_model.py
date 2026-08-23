import logging

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from model import GPT, Attention
from train import TextDataset

logging.basicConfig(
    format='%(astime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.DEBUG
)

@pytest.fixture
def device():
    try:
        if torch.mps.is_available():
            device = 'mps'
    except Exception as e:
        logging.warning(
            'torch.mps.is_available() call failed because of the following: %s\nchecking for CUDA now', e)
        if torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    return device

@pytest.fixture
def vocab_size():
    return 8

@pytest.fixture
def batch_size():
    return 4

@pytest.fixture
def context_length():
    return 8

@pytest.fixture
def embed_dim():
    return 16

@pytest.fixture
def n_blocks():
    return 2

@pytest.fixture
def n_heads():
    return 4

@pytest.fixture
def sequence_length():
    return 20

@pytest.fixture
def dropout_rate():
    return 0.2

@pytest.fixture
def sample_batch(vocab_size, batch_size, context_length, device):
    return torch.randint(0, vocab_size, (batch_size, context_length)).to(device)

@pytest.fixture
def embed_batch(batch_size, context_length, embed_dim, device):
    return torch.rand((batch_size, context_length, embed_dim)).to(device)

@pytest.fixture
def token_sequence(vocab_size, sequence_length, device):
    return torch.randint(0, vocab_size, (sequence_length,)).to(device)

@pytest.fixture
def small_gpt(vocab_size, context_length, embed_dim, n_blocks, n_heads, dropout_rate, device):
    return GPT(
        vocab_size=vocab_size,
        context_length=context_length,
        embed_dim=embed_dim,
        n_blocks=n_blocks,
        n_heads=n_heads,
        dropout_rate=dropout_rate
    ).to(device)

def test_forward_shape(small_gpt, sample_batch, batch_size, context_length, vocab_size):
    out = small_gpt(sample_batch)
    assert out.shape == (batch_size, context_length, vocab_size) 

def test_attn_seq(embed_batch, dropout_rate, device):
    seq = embed_batch[0]
    shape = seq.shape
    attn = Attention(shape[-1], shape[-1], dropout_rate).to(device)
    out = attn(seq)
    assert out.shape == shape

def test_attn_batch(embed_batch, dropout_rate, device):
    embed_dim = embed_batch.shape[-1]
    attn = Attention(embed_dim, embed_dim, dropout_rate).to(device)
    out = attn(embed_batch)
    assert out.shape == embed_batch.shape

def test_future_token_change(sample_batch, small_gpt, vocab_size):
    small_gpt.eval()
    out = small_gpt(sample_batch)
    t0_distribution = out[:, 0, :]
    future_changed = sample_batch.clone().detach()
    future_changed[:, -1] = torch.randint_like(future_changed[:, -1], 0, vocab_size)
    new_out = small_gpt(future_changed)
    new_distribution = new_out[:, 0, :]
    assert torch.allclose(t0_distribution, new_distribution)

def test_loss(token_sequence, context_length, small_gpt, vocab_size, batch_size):
    ds = TextDataset(token_sequence, context_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    x, y = next(iter(loader))
    logging.debug(x)
    logging.debug(y)
    out = small_gpt(x)
    logging.debug(out.shape)
    loss = torch.nn.functional.cross_entropy(out.reshape(-1, vocab_size), y.reshape(-1))
    logging.debug(loss)
    random_loss = -np.log(1/vocab_size)
    logging.debug(random_loss)
    assert np.isclose(random_loss, loss.item(), rtol=0.5)

def test_dataset_bounds(token_sequence, context_length):
    ds = TextDataset(token_sequence, context_length)
    assert len(ds) == len(token_sequence) - context_length

    x, y = ds[len(ds) - 1]
    assert x.shape == (context_length,)
    assert y.shape == (context_length,)

    seq_x0 = token_sequence[:context_length]
    seq_y0 = token_sequence[1:context_length+1]
    x0, y0 = ds[0]
    assert torch.equal(x0, seq_x0)
    assert torch.equal(y0, seq_y0)

def test_generation(small_gpt, device):
    n_tokens = 100
    result = small_gpt.generate(n_tokens)
    assert len(result) == n_tokens

    assert all(t.device.type == device for t in result)
