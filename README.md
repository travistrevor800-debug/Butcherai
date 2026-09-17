# Butcher AI

From-scratch language model foundation.

## First run
```bash
python -m venv .venv
# activate the environment
pip install -r requirements.txt
python model/train.py
python model/generate.py
```

The model is randomly initialized and trained on the local dataset in `data/raw`.
No OpenAI API or pretrained model weights are used.
