from pathlib import Path
import random
import torch
from .model import ButcherAI
from .config import *

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

def load_text():
    texts = []
    for p in RAW.glob("*.txt"):
        texts.append(p.read_text(encoding="utf-8"))
    text = "\n\n".join(texts).strip()
    if not text:
        raise RuntimeError("Add training text to data/raw/*.txt")
    # Temporary byte-level encoding for the first pipeline test.
    return text.encode("utf-8")

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    data = torch.tensor(list(load_text()), dtype=torch.long)
    vocab = max(VOCAB_SIZE, int(data.max().item()) + 1)

    model = ButcherAI()
    # This first scaffold uses byte IDs; tokenizer integration follows.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for step in range(STEPS):
        if len(data) <= BLOCK_SIZE + 1:
            raise RuntimeError("Training corpus is too small for BLOCK_SIZE.")
        starts = torch.randint(0, len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
        x = torch.stack([data[s:s+BLOCK_SIZE] for s in starts])
        y = torch.stack([data[s+1:s+BLOCK_SIZE+1] for s in starts])

        # Keep the first model test within the embedding range.
        x = x % VOCAB_SIZE
        y = y % VOCAB_SIZE

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"step={step} loss={loss.item():.4f}")

    torch.save(model.state_dict(), OUT / "butcher_ai_v0.pt")
    print(f"Saved {OUT / 'butcher_ai_v0.pt'}")

if __name__ == "__main__":
    main()
