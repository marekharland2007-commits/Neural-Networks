import torch
from torch.utils.data import DataLoader
from Model import SimpleTokenizer, GPTDataset, GPT
import torch.nn.functional as F

from Training import compute_perplexity, generate

with open('miniGPT/data/frankenstein_cleaned.txt', "r", encoding="utf-8") as f:
    text = f.read()

block_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = SimpleTokenizer(text)
tokens = tokenizer.encode(text)
dataset = GPTDataset(tokens, block_size)
model = GPT(len(tokenizer.vocab), block_size=block_size).to(device)
model.load_state_dict(torch.load("miniGPT/model/gpt_monster.pth", map_location=device))

blocks = 100
prompt = "Great God!"
generated_text = generate(model, prompt, tokenizer)
print(f"Prompt: {prompt}")
for i in range(blocks):
    generated_text += generate(model, prompt+generated_text, tokenizer)

print(f"Generated text: {generated_text}")
