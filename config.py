# Model / training hyperparameters.
# VOCAB_SIZE is the *maximum* BPE vocabulary; the real size is whatever the
# tokenizer learns from your corpus (small corpus -> smaller vocab).
VOCAB_SIZE = 8000
BLOCK_SIZE = 128
N_EMBD = 256
N_HEAD = 4
N_LAYER = 6
DROPOUT = 0.1
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
STEPS = 2000
EVAL_EVERY = 100
VAL_FRACTION = 0.1
SEED = 42

# Generation defaults
MAX_NEW_TOKENS = 120
TEMPERATURE = 0.8
TOP_K = 40
