
# Read the dataset
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Get all unique characters
chars = sorted(list(set(text)))

# Vocabulary size
vocab_size = len(chars)

print("".join(chars))
print("Vocabulary size:", vocab_size)

import torch

# Encode the entire dataset
data = torch.tensor(encode(text), dtype=torch.long)

print("Data shape:", data.shape)
print("First 100 encoded characters:")
print(data[:100])