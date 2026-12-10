import math

import torch
import torch.nn.functional as F
from Model import GPT, GPTDataset
from torch.utils.data import DataLoader, Dataset

from datasets import load_dataset
from transformers import AutoTokenizer

block_size = 256
batch_size = 64  # Reduced for stability
max_vocab_size = 10000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load dataset
hf_dataset = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")

# Load tokenizer ONCE
tokenizer = AutoTokenizer.from_pretrained("t5-small")

# Convert HF dataset to PyTorch Dataset
class HFToPyTorchDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, block_size):
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.block_size = block_size

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        text = str(item['messages'])
        tokens = self.tokenizer.encode(text)

        # Pad to block_size instead of just truncating
        if len(tokens) < self.block_size:
            tokens = tokens + [0] * (self.block_size - len(tokens))  # Pad with 0 (pad token)
        else:
            tokens = tokens[:self.block_size]

        x = tokens[:self.block_size]
        y = tokens[1:self.block_size+1]

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

# Create dataset and loader
dataset = HFToPyTorchDataset(hf_dataset, tokenizer, block_size=block_size)
model = GPT(len(tokenizer.vocab), block_size=block_size).to(device)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
loss_fn = torch.nn.CrossEntropyLoss()



def compute_perplexity(model, data_loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction='sum')
            total_loss += loss.item()
            total_tokens += y.numel()
    return math.exp(total_loss / total_tokens)

def train():
    epochs = 50
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} | Loss: {loss.item()} | Perplexity: {compute_perplexity(model, loader, device)}")

    torch.save(model.state_dict(), "miniGPT/model/gpt_monster.pth")

def generate(model, start_text, tokenizer, max_new_tokens=20):
    model.eval()
    with torch.no_grad():
        tokens = tokenizer.encode(start_text)
        tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

        for _ in range(max_new_tokens):
            tokens = tokens[:, -block_size:]
            logits = model(tokens)
            logits = logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
        generated_ids = tokens[0].tolist()
        return tokenizer.decode(generated_ids)

if __name__ == "__main__":
    train()

    model.load_state_dict(torch.load("miniGPT/model/gpt_monster.pth", map_location=device))

    start_text = "Great God! what a scene has just taken place!"
    print(f"Generating text starting with: '{start_text}'")
    generated_text = generate(model, start_text, tokenizer)
    print(generated_text)

    with open("miniGPT/model/trainingLog.txt", "a") as f:
        f.write(f"Final Perplexity: {compute_perplexity(model, loader, device):.4f}\n")

        f.write(f"Start text: {start_text}\n")
        f.write(f"Generated text: {generated_text}\n")
