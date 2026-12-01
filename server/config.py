"""All server settings, read from environment variables so the benchmark can flip them."""
import os

# "batching" groups requests into batches; "baseline" runs each request alone.
MODE = os.getenv("MODE", "batching")

# "mock" sleeps to simulate compute; "distilbert" runs a real sentiment model on CPU.
MODEL = os.getenv("MODEL", "mock")

# A batch is flushed when it reaches MAX_BATCH_SIZE requests
# or when its oldest request has waited MAX_WAIT_MS, whichever comes first.
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
MAX_WAIT_MS = float(os.getenv("MAX_WAIT_MS", "10"))

# Mock model cost: one call on a batch of n items takes FIXED + PER_ITEM * n milliseconds.
MOCK_FIXED_MS = float(os.getenv("MOCK_FIXED_MS", "50"))
MOCK_PER_ITEM_MS = float(os.getenv("MOCK_PER_ITEM_MS", "2"))
