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


# Model hyperparameters
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 100
n_layer = 4
n_head = 4
n_embd = 32
head_size = 16
dropout = 0.2
batch_size = 4
block_size = 64

TRAIN_MODEL = False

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

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()

    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()
    return out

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

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Get predictions
            logits, loss = self(idx)

            # Get predictions for the last character
            logits = logits[:, -1, :]

            # Convert scores into probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample the next character
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append the new character
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            'tril',
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1)
        wei = wei * (k.shape[-1] ** -0.5)

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float('-inf')
        )

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        )

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)

            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

model = BigramLanguageModel()

# Create optimizer
if TRAIN_MODEL:
    model = GPTLanguageModel()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    # Keep your existing training loop here.

    # Keep your torch.save(...) code here.

context = torch.tensor(
    [encode("First Citizen:")],
    dtype=torch.long
)

generated = model.generate(context, max_new_tokens=500)

print(decode(generated[0].tolist()))

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'vocab_size': vocab_size,
    'block_size': block_size,
    'n_embd': n_embd,
    'n_head': n_head,
    'n_layer': n_layer,
    'stoi': stoi,
    'itos': itos
}, 'mini_gpt_checkpoint.pth')

print("GPT model saved successfully!")

for iter in range(max_iters):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {iter}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Generate text
checkpoint = torch.load(
    'mini_gpt_checkpoint.pth',
    map_location='cpu',
    weights_only=False
)

loaded_model = GPTLanguageModel()
loaded_model.load_state_dict(checkpoint['model_state_dict'])
loaded_model.eval()

print("GPT checkpoint loaded successfully!")

context = torch.tensor(
    [encode("First Citizen:")],
    dtype=torch.long
)

generated = loaded_model.generate(
    context,
    max_new_tokens=500
)

print(decode(generated[0].tolist()))
# Test self-attention head

# Create sample token embeddings
x = torch.randn(batch_size, block_size, n_embd)

# Create one attention head
head = Head(head_size)

# Pass embeddings through attention
out = head(x)

model = GPTLanguageModel()

xb, yb = get_batch('train')
logits, loss = model(xb, yb)

print("Logits shape:", logits.shape)
print("Loss:", loss.item())