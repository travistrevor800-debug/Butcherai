from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "butcher_tokenizer.json"

def train_tokenizer():
    corpus = [str(p) for p in RAW.glob("*.txt")]
    if not corpus:
        raise RuntimeError("Put training text files in data/raw first.")

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel()
    trainer = BpeTrainer(
        vocab_size=8000,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
    )
    tokenizer.train(corpus, trainer)
    tokenizer.save(str(OUT))
    return tokenizer

if __name__ == "__main__":
    train_tokenizer()
    print(f"Saved tokenizer to {OUT}")
