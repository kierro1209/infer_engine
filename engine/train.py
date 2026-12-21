from datasets import load_dataset

ds = load_dataset(
    "HuggingFaceTB/smollm-corpus",
    "cosmopedia-v2",  # pick one config
    split="train",
    streaming=True,
)

for row in ds:
    text = row["text"]  # column name depends on the subset
    # ... tokenize / train step ...
    break  # remove once your loop is real