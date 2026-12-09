from datasets import load_dataset
from Model import BetterTokenizer

# Load dataset
dataset = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")

# Check available columns
print(dataset.column_names)

# Extract text column (adjust to your actual column name)
text_column = dataset['messages']  # or dataset['conversation'] etc.

# Combine all text
text = ' '.join([str(x) for x in text_column])

# Tokenize
tokenizer = BetterTokenizer(text, max_vocab_size=10000)
