
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# --------------------------------
# STEP 1: Read the training dataset
# --------------------------------

text = Path("data/input.txt").read_text(encoding="utf-8")

# --------------------------------
# STEP 2: Create vocabulary
# --------------------------------

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(text):
    return [stoi[ch] for ch in text]

def decode(numbers):
    return ''.join([itos[i] for i in numbers])

# Convert text into tensor
data = torch.tensor(encode(text), dtype=torch.long)

# --------------------------------
# STEP 3: Create input and target
# --------------------------------

x = data[:-1].unsqueeze(0)
y = data[1:].unsqueeze(0)

# --------------------------------
# STEP 4: Build Bigram Model
# --------------------------------

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(            #This creates a learnable table of numbers
            vocab_size, vocab_size
        )

    def forward(self, idx, targets=None):

        # Get prediction scores
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

# --------------------------------
# STEP 5: Create model
# --------------------------------

model = BigramLanguageModel(vocab_size)

# --------------------------------
# STEP 6: Create optimizer
# --------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.01
)

# --------------------------------
# STEP 7: Train the model
# --------------------------------

for step in range(1000):

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)          #Learnig begins here

    loss.backward()

    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")

# --------------------------------
# STEP 8: Generate text
# --------------------------------

@torch.no_grad()
def generate(idx, max_new_tokens):

    for _ in range(max_new_tokens):

        logits, loss = model(idx)

        # Get scores for the last character
        logits = logits[:, -1, :]

        # Convert scores into probabilities
        probabilities = F.softmax(logits, dim=-1)

        # Sample the next character
        idx_next = torch.multinomial(
            probabilities, num_samples=1
        )

        # Add new character to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

# Start generation with a single character
start = torch.zeros((1, 1), dtype=torch.long)

generated = generate(start, 100)

print("\nGenerated text:")
print(decode(generated[0].tolist()))
