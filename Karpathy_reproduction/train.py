# 1. Read the dataset
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Create vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 3. Create mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 4. Encoder and decoder
def encode(s):
    return [stoi[c] for c in s]

def decode(numbers):
    return ''.join([itos[i] for i in numbers])

# 5. Import PyTorch
import torch

# 6. Convert text into a tensor
data = torch.tensor(encode(text), dtype=torch.long)

print("Vocabulary size:", vocab_size)
print("Data shape:", data.shape)

# 7. Split into training and validation
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

print("Training data size:", len(train_data))
print("Validation data size:", len(val_data))