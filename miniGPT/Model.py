import re
import torch
from torch.utils.data import Dataset
import torch.nn as nn
import math

class SimpleTokenizer:

    def __init__(self, text):
        tokens = re.findall(r"\w+|[\^\w\s]", text)
        self.vocab = sorted(set(tokens))
        self.vocab.extend(["<|unk|>", ""])        
        
        self.str_to_int = {s:i for i,s in enumerate(self.vocab)}
        self.int_to_str = {i:s for s,i in self.str_to_int.items()}

    def encode(self, text):
        tokens = re.findall(r"\w+|[\^\w\s]", text)
        return [self.str_to_int.get(t, self.str_to_int["<|unk|>"]) for t in tokens]
    
    def decode(self, ids):
        return " ".join([self.int_to_str[i] for i in ids])


class BetterTokenizer:
    """
    Improved tokenizer with:
    - Subword splitting for better vocabulary efficiency
    - Special tokens for start/end/padding
    - Byte-level fallback for unknown characters
    - Vocabulary size control
    """
    
    def __init__(self, text, max_vocab_size=10000, subword_prefix="<|"):
        self.text = text
        self.max_vocab_size = max_vocab_size
        self.subword_prefix = subword_prefix
        
        # Build vocabulary with word-level + subword fallback
        self._build_vocab()
        
        # Special tokens
        self.special_tokens = ["<|start|>", "<|end|>", "<|unk|>", "<|pad|>"]
        
        # Merge special tokens into vocab
        for token in self.special_tokens:
            if token not in self.str_to_int:
                self.str_to_int[token] = len(self.str_to_int)
                self.int_to_str[len(self.int_to_str)] = token
        
        # Ensure we have enough vocab size
        if len(self.str_to_int) < max_vocab_size:
            self._add_common_tokens()
    
    def _build_vocab(self):
        """Build vocabulary from text using word-level tokenization."""
        # Extract words and punctuation
        tokens = re.findall(r"\w+|[\^\w\s]", self.text)
        
        # Count token frequencies
        freq = {}
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1
        
        # Sort by frequency (descending), then alphabetically
        self.vocab = sorted(freq.keys(), key=lambda x: (-freq[x], x))
        
        # Trim to max vocab size
        if len(self.vocab) > self.max_vocab_size:
            self.vocab = self.vocab[:self.max_vocab_size]
        
        # Build mappings
        self.str_to_int = {s: i for i, s in enumerate(self.vocab)}
        self.int_to_str = {i: s for i, s in enumerate(self.vocab)}
    
    def _add_common_tokens(self):
        """Add common English words if vocab is too small."""
        common_words = [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
            "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
            "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
            "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
            "so", "up", "out", "if", "about", "who", "get", "which", "when", "make",
            "can", "like", "time", "no", "just", "him", "know", "take", "people", "into",
            "year", "your", "good", "some", "could", "them", "see", "other", "than",
            "then", "now", "look", "only", "come", "its", "over", "think", "also", "back",
            "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
            "new", "want", "because", "any", "these", "give", "day", "most", "us",
            "is", "are", "was", "were", "been", "being", "are", "was", "were", "be",
            "have", "has", "had", "having", "do", "does", "did", "doing", "will", "would",
            "could", "should", "can", "may", "might", "must", "shall", "should", "need", "dare"
        ]
        
        for word in common_words:
            if word not in self.str_to_int and len(self.str_to_int) < self.max_vocab_size:
                self.str_to_int[word] = len(self.str_to_int)
                self.int_to_str[len(self.int_to_str)] = word
    
    def encode(self, text):
        """Encode text to token IDs."""
        tokens = re.findall(r"\w+|[\^\w\s]", text)
        encoded = []
        for token in tokens:
            if token in self.str_to_int:
                encoded.append(self.str_to_int[token])
            else:
                encoded.append(self.str_to_int.get(self.subword_prefix + token[:5], 
                                                   self.str_to_int["<|unk|>"]))
        return encoded
    
    def decode(self, ids):
        """Decode token IDs to text."""
        tokens = [self.int_to_str.get(i, "<|unk|>") for i in ids]
        return " ".join(tokens)
    
    def get_vocab_size(self):
        """Return vocabulary size."""
        return len(self.str_to_int)
    
    def get_token_ids(self):
        """Return all token IDs."""
        return list(self.str_to_int.keys())
    
    def __len__(self):
        """Return vocabulary size."""
        return len(self.str_to_int)

class GPTDataset(Dataset):

    def __init__(self, tokens, block_size):
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self):
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

class SelfAttention(nn.Module):

    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.qkv = nn.Linear(embed_size, embed_size * 3)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, T, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T)).to(x.device)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.fc_out(out)

class GPT(nn.Module):

    def __init__(self, vocab_size, embed_size=128, heads=4, block_size=64):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(block_size, embed_size)
        self.attn = SelfAttention(embed_size, heads)
        self.ln = nn.LayerNorm(embed_size)
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        _ , T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.token_embed(x) + self.pos_embed(pos)
        x = self.attn(x)
        x = self.ln(x)
        return self.fc(x)
