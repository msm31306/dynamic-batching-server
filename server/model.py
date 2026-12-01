"""Models. Each one exposes predict(texts: list[str]) -> list[dict], one output per input, same order.

predict() is a normal blocking function. The server runs it with asyncio.to_thread
so the event loop stays free to accept new requests while the model computes.
"""
import time


class MockModel:
    """Pretends to be a model: a batch of n costs fixed_ms + per_item_ms * n.

    The fixed cost stands in for per-call overhead (kernel launches, weight loads,
    Python overhead). It is paid once per call, so batching amortizes it.
    """

    def __init__(self, fixed_ms: float = 50, per_item_ms: float = 2):
        self.fixed_ms = fixed_ms
        self.per_item_ms = per_item_ms

    def predict(self, texts: list[str]) -> list[dict]:
        time.sleep((self.fixed_ms + self.per_item_ms * len(texts)) / 1000)
        # Echo the input back so tests can check each caller got its own answer.
        return [{"label": "POSITIVE" if len(t) % 2 == 0 else "NEGATIVE", "echo": t} for t in texts]


class DistilBertModel:
    """Real CPU model: DistilBERT fine-tuned on SST-2 (positive/negative sentiment)."""

    NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

    def __init__(self):
        # Imported here so the mock-only setup does not need torch installed.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.NAME).eval()
        self.labels = self.model.config.id2label

    def predict(self, texts: list[str]) -> list[dict]:
        # Pad every text in the batch to the longest one so they form one tensor.
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with self.torch.inference_mode():
            probs = self.model(**inputs).logits.softmax(dim=-1)
        scores, ids = probs.max(dim=-1)
        return [
            {"label": self.labels[int(i)], "score": round(float(s), 4)}
            for i, s in zip(ids, scores)
        ]


def load_model(name: str):
    if name == "mock":
        from server import config

        return MockModel(config.MOCK_FIXED_MS, config.MOCK_PER_ITEM_MS)
    if name == "distilbert":
        return DistilBertModel()
    raise ValueError(f"unknown model: {name}")
