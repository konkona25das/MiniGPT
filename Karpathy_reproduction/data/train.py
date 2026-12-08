
# 1. Read the dataset
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Get all unique characters
chars = sorted(list(set(text)))

# 3. Vocabulary size
vocab_size = len(chars)

print("Vocabulary size:", vocab_size)

# 4. Create character-to-integer mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# 5. Create integer-to-character mapping
itos = {i: ch for i, ch in enumerate(chars)}

# 6. Encoder: characters to numbers
def encode(s):
    return [stoi[c] for c in s]

# 7. Decoder: numbers to characters
def decode(numbers):
    return ''.join([itos[i] for i in numbers])

# 8. Test encoder and decoder
sample = "First Citizen"
encoded = encode(sample)
decoded = decode(encoded)

print("Original:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)

# 9. Import PyTorch
import torch

# 10. Encode the entire dataset
data = torch.tensor(encode(text), dtype=torch.long)

print("Data shape:", data.shape)
print("First 100 encoded characters:")
print(data[:100])

# Convert the entire dataset into a PyTorch tensor
data = torch.tensor(encode(text), dtype=torch.long)

print("Data shape:", data.shape)
print("First 100 encoded characters:")
print(data[:100])