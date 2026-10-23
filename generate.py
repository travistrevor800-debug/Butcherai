import torch

from .config import BLOCK_SIZE, MAX_NEW_TOKENS, TEMPERATURE, TOP_K
from .model import ButcherAI
from .tokenizer import PROCESSED, load_tokenizer

CHECKPOINT = PROCESSED / "butcher_ai_v0.pt"
_cache = {}


def load():
    """Load tokenizer + model once and reuse."""
    if "model" not in _cache:
        if not CHECKPOINT.exists():
            raise RuntimeError("Train the model first: python -m model.train")
        ckpt = torch.load(CHECKPOINT, map_location="cpu")
        model = ButcherAI(ckpt["vocab_size"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _cache["model"] = model
        _cache["tok"] = load_tokenizer()
    return _cache["model"], _cache["tok"]


@torch.no_grad()
def generate(user_text, max_new_tokens=MAX_NEW_TOKENS,
             temperature=TEMPERATURE, top_k=TOP_K) -> str:
    model, tok = load()
    prompt = f"User: {user_text}\nButcher AI:"
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
    eos_id = tok.token_to_id("<eos>")
    start = ids.size(1)

    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, -BLOCK_SIZE:])
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            k = min(top_k, logits.size(-1))
            cutoff = torch.topk(logits, k).values[:, -1, None]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        ids = torch.cat([ids, next_id], dim=1)
        if next_id.item() == eos_id:
            break
        # Stop when the model starts writing the next "User:" turn.
        if "\nUser:" in tok.decode(ids[0, start:].tolist()):
            break

    reply = tok.decode(ids[0, start:].tolist())
    return reply.split("\nUser:")[0].strip()


def main():
    print("Butcher AI (Ctrl+C to quit)")
    while True:
        text = input("You: ")
        print("Butcher AI:", generate(text))


if __name__ == "__main__":
    main()
