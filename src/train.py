import logging
from pathlib import Path
import pickle
from time import time

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO
)

import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

from tokenizer import Tokenizer
from model import GPT

class TextDataset(Dataset):
    def __init__(self, tokens, context_length):
        self.tokens = tokens
        self.context_length = context_length

    def __len__(self):
        # if I want to slice the entire dataset then I get tokens[:len(tokens)]
        # because during slicing the edge is not included
        # at position i we have x[i:i+context_length], y[i+1:i+context_length+1]
        # so if I want to include the entire dataset I want to have
        # i + context_length + 1 = len(tokens)
        # which gives me i = len(tokens) - context_length - 1
        # and since python runs zero-indexing the actual len is +1
        return len(self.tokens) - self.context_length

    def __getitem__(self, idx):
        x = self.tokens[idx:idx+self.context_length]
        y = self.tokens[idx+1:idx+self.context_length+1]
        return (x, y)

def train(context_length, batch_size, embed_dim, n_blocks, n_heads, lr, dropout_rate, epochs):

    try:
        if torch.mps.is_available():
            device = 'mps'
    except Exception as e:
        logging.warning('torch.mps is not available')
        if torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
    logging.info('Using device %s', device)
    with open('data/input.txt', 'r') as f:
        text = f.read()
    tokenizer = Tokenizer(text)
    token_list = torch.tensor(tokenizer.tokenize(), device=device)
    train_split = int(len(token_list) * 0.9)
    train_ds = TextDataset(token_list[:train_split], context_length)
    val_ds = TextDataset(token_list[train_split:], context_length)
    if device == 'cpu':
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    else:
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True)
    n_batches = len(loader)
    logging.info('Number of training batches: %d', n_batches)

    model = GPT(
        vocab_size=tokenizer.vocab_size,
        context_length=context_length,
        embed_dim=embed_dim,
        n_blocks=n_blocks,
        n_heads=n_heads,
        dropout_rate=dropout_rate,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    checkpoints_path = Path(f'model/{time()}/')
    checkpoints_path.mkdir(parents=True, exist_ok=True)

    for e in range(epochs):
        logging.info('Starting training at epoch %d', e)
        epoch_train_loss = []
        epoch_val_loss = []

        model.train()
        for idx, (x, y) in enumerate(loader):
            optimizer.zero_grad()
            out = model(x)
            y_true = y.reshape(-1)
            y_score = out.reshape(-1, tokenizer.vocab_size)
            loss = torch.nn.functional.cross_entropy(y_score, y_true)
            loss_numeric = loss.item()
            if idx % (n_batches // 20) == 0:
                logging.info('Loss at step %d: %.5f', idx, loss_numeric)
            epoch_train_loss.append(loss_numeric)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x)
                y_true = y.reshape(-1)
                y_score = out.reshape(-1, tokenizer.vocab_size)
                loss = torch.nn.functional.cross_entropy(y_score, y_true)
                epoch_val_loss.append(loss.item())

        logging.info(
            'Epoch #%d, mean training loss is: %.5f, '
            'mean val loss is: %.5f',
            e, np.mean(epoch_train_loss), np.mean(epoch_val_loss)
        )

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        with open(checkpoints_path / 'train_losses.pkl', 'wb') as f:
            pickle.dump(train_losses, f)
            
        with open(checkpoints_path / 'val_losses.pkl', 'wb') as f:
            pickle.dump(val_losses, f)

        torch.save(model.state_dict(), checkpoints_path / f'checkpoint_{e}.pt')

    return (model, train_losses, val_losses)