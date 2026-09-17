from pathlib import Path
import torch
from .model import ButcherAI
from .config import BLOCK_SIZE, VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "processed" / "butcher_ai_v0.pt"

def main():
    if not WEIGHTS.exists():
        raise RuntimeError("Train the model first: python -m model.train")

    model = ButcherAI()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    prompt = input("You: ")
    ids = torch.tensor(
        [[b % VOCAB_SIZE for b in prompt.encode("utf-8")]],
        dtype=torch.long
    )

    with torch.no_grad():
        for _ in range(120):
            context = ids[:, -BLOCK_SIZE:]
            logits, _ = model(context)
            next_id = torch.multinomial(
                torch.softmax(logits[:, -1, :], dim=-1), 1
            )
            ids = torch.cat([ids, next_id], dim=1)

    output = bytes(int(x) % 256 for x in ids[0].tolist())
    print("Butcher AI:", output.decode("utf-8", errors="replace"))

if __name__ == "__main__":
    main()
