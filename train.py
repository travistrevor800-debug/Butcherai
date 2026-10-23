import random

import torch

from .config import (
    BATCH_SIZE, BLOCK_SIZE, EVAL_EVERY, LEARNING_RATE, SEED, STEPS, VAL_FRACTION,
)
from .model import ButcherAI
from .tokenizer import PROCESSED, RAW, corpus_files, train_tokenizer

CHECKPOINT = PROCESSED / "butcher_ai_v0.pt"


def load_text() -> str:
    texts = [open(p, encoding="utf-8").read() for p in corpus_files()]
    text = "\n\n".join(texts).strip()
    if not text:
        raise RuntimeError(f"Add training text to {RAW}/**/*.txt")
    return text


def get_batch(data, block, batch_size):
    starts = torch.randint(0, len(data) - block - 1, (batch_size,))
    x = torch.stack([data[s : s + block] for s in starts])
    y = torch.stack([data[s + 1 : s + block + 1] for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, data, block, batches=10):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, block, BATCH_SIZE)
        losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    tokenizer = train_tokenizer()  # always retrain so it matches the corpus
    vocab_size = tokenizer.get_vocab_size()
    ids = tokenizer.encode(load_text()).ids
    data = torch.tensor(ids, dtype=torch.long)
    print(f"corpus: {len(data)} tokens, vocab: {vocab_size}")

    if len(data) < 32:
        raise RuntimeError("Corpus is far too small. Add more text to data/raw.")

    split = max(int(len(data) * (1 - VAL_FRACTION)), 16)
    train_data, val_data = data[:split], data[split:]
    # Fall back to the training slice if the validation slice is too short.
    if len(val_data) < 16:
        val_data = train_data
    block = min(BLOCK_SIZE, len(train_data) - 2, len(val_data) - 2)

    model = ButcherAI(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for step in range(STEPS):
        x, y = get_batch(train_data, block, BATCH_SIZE)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == STEPS - 1:
            val = evaluate(model, val_data, block)
            print(f"step={step} train_loss={loss.item():.4f} val_loss={val:.4f}")

    torch.save({"state_dict": model.state_dict(), "vocab_size": vocab_size}, CHECKPOINT)
    print(f"Saved {CHECKPOINT}")


if __name__ == "__main__":
    main()
