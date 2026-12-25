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

# Hyperparameters
batch_size = 4
block_size = 8

# Generate a batch of data
def get_batch(split):

    # Select training or validation data
    data = train_data if split == 'train' else val_data

    # Random starting positions
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # Input sequences
    x = torch.stack([data[i:i+block_size] for i in ix])

    # Target sequences (one character ahead)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    return x, y

# Test the batch loader
xb, yb = get_batch('train')

print("Input shape:", xb.shape)
print("Target shape:", yb.shape)

print("Input batch:")
print(xb)

print("Target batch:")
print(yb)


import torch.nn as nn
import torch.nn.functional as F

# Bigram Language Model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Each token directly reads logits for the next token
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # Get logits for each token
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

model = BigramLanguageModel()

logits, loss = model(xb, yb)

print("Logits shape:", logits.shape)
print("Loss:", loss)