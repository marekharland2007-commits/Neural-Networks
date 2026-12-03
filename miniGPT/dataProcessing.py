import re
from pathlib import Path

with open('miniGPT/data/frankenstein.txt', "r", encoding="utf-8") as f:
    text = f.read()

text = re.sub(r"\s+", " ", text).strip()

Path("miniGPT/data/frankenstein_cleaned.txt").write_text(text, encoding="utf-8")
