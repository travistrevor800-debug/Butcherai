Butcher AI
A small language model trained from scratch (PyTorch). No OpenAI API and no
pretrained weights are used.
Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Train, chat, serve
Run everything from the repo root, as modules:
```bash
python -m model.train            # trains tokenizer + model -> data/processed/
python -m model.generate         # chat in the terminal
uvicorn server:app --host 127.0.0.1 --port 8000
```
API: `GET /health`, `POST /chat` with `{"prompt": "..."}`.
What changed from the first scaffold
Files now live in a `model/` package (the old relative imports could not run).
The BPE tokenizer is actually used for training and generation.
Checkpoint stores the vocab size; train/validation loss is reported.
`/chat` runs real inference once a checkpoint exists (503 before that).
Sampling uses temperature and top-k and stops at the next `User:` turn.
Reality check on capability
This config is ~5M parameters. A model that size trained on a few hundred
bytes can only parrot its training text. Skill in security, software
engineering, networking, forex or creative writing comes from (1) a much larger
model and (2) a lot of good data. See `data/raw/DATA_GUIDE.md`.
