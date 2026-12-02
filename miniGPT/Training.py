import math
import torch
from torch.utils.data import DataLoader
from Model import SimpleTokenizer, GPTDataset, GPT
import torch.nn.functional as F


with open('miniGPT/Data/frankenstein.txt', "r", encoding="utf-8") as f:
    text = f.read()

block_size = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = SimpleTokenizer(text)
tokens = tokenizer.encode(text)
dataset = GPTDataset(tokens, block_size)
model = GPT(len(tokenizer.vocab)).to(device)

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
    batch_size = 64
    epochs = 10

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    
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
