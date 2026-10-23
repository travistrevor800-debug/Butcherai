from pathlib import Path

from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from .config import VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TOKENIZER_PATH = PROCESSED / "butcher_tokenizer.json"

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def corpus_files():
    # Recursive, so you can organise data/raw/ into sub-folders per topic.
    return sorted(str(p) for p in RAW.rglob("*.txt"))


def train_tokenizer() -> Tokenizer:
    files = corpus_files()
    if not files:
        raise RuntimeError("Put training .txt files in data/raw first.")

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),  # every byte is representable
    )
    tokenizer.train(files, trainer)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))
    return tokenizer


def load_tokenizer() -> Tokenizer:
    if not TOKENIZER_PATH.exists():
        raise RuntimeError("Tokenizer missing. Run: python -m model.train")
    return Tokenizer.from_file(str(TOKENIZER_PATH))


if __name__ == "__main__":
    tok = train_tokenizer()
    print(f"Saved tokenizer ({tok.get_vocab_size()} tokens) to {TOKENIZER_PATH}")
