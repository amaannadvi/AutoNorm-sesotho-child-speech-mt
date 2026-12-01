"""
Download the model into the HuggingFace cache ahead of the first run, so a
training job does not spend its first minutes pulling 4.4 GB -- and so a
network outage fails here, cheaply, instead of at the start of an overnight
run. Re-running is a cache hit, not a re-download.

MODEL_NAME selects the size (default google/byt5-base, the one assigned
to this machine).
"""
import os

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = os.environ.get("MODEL_NAME", "google/byt5-base")

AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"cached {MODEL_NAME}: {params:.2f}M params")
print(f"cache: {os.environ.get('HF_HOME', '(default)')}")
