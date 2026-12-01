import torch
from pathlib import Path
import gpt_model
from gpt_model import GPTLanguageModel

# Load dataset
text = Path("data/input.txt").read_text(encoding="utf-8")

# Character tokenizer
# Character tokenizer
chars = sorted(list(set(text)))

vocab_size = len(chars)

print("Vocabulary size:", vocab_size)
block_size = 128
n_embd = 64
n_head = 4
n_layer = 2

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(tokens):
    return ''.join([itos[i] for i in tokens])

# Convert text into tensor
data = torch.tensor(encode(text), dtype=torch.long)

# Split training and validation data
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

# Model settings
batch_size = 4



gpt_model.vocab_size = vocab_size
gpt_model.block_size = block_size
gpt_model.n_embd = n_embd
gpt_model.n_head = n_head
gpt_model.n_layer = n_layer

max_iters = 10000
learning_rate = 0.001

# Get random batches
def get_batch():

    ix = torch.randint(
        len(train_data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        train_data[i:i+block_size]
        for i in ix
    ])

    y = torch.stack([
        train_data[i+1:i+block_size+1]
        for i in ix
    ])

    return x, y

@torch.no_grad()
def estimate_loss():
    model.eval()

    losses = {}

    for split_name, dataset in [
        ("train", train_data),
        ("val", val_data)
    ]:
        batch_losses = []

        for _ in range(50):
            ix = torch.randint(
                len(dataset) - block_size,
                (batch_size,)
            )

            x = torch.stack([
                dataset[i:i + block_size]
                for i in ix
            ])

            y = torch.stack([
                dataset[i + 1:i + block_size + 1]
                for i in ix
            ])

            logits, loss = model(x, y)
            batch_losses.append(loss.item())

        losses[split_name] = sum(batch_losses) / len(batch_losses)

    model.train()
    return losses


# Create model
model = GPTLanguageModel()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# Training
for step in range(max_iters):

    if step % 500 == 0:
        losses = estimate_loss()
        print(
            f"Step {step}: "
            f"Train loss = {losses['train']:.4f}, "
            f"Validation loss = {losses['val']:.4f}"
        )

    x, y = get_batch()

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Save trained model
torch.save({
    "model_state_dict": model.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "vocab_size": vocab_size,
    "block_size": block_size,
    "n_embd": gpt_model.n_embd,
    "n_head": gpt_model.n_head,
    "n_layer": gpt_model.n_layer
}, "mini_gpt_checkpoint.pth")

print("Model saved successfully!")

# Generate text
def generate(model, idx, max_new_tokens):

    for _ in range(max_new_tokens):

        idx_cond = idx[:, -block_size:]

        logits, loss = model(idx_cond)

        logits = logits[:, -1, :]

        probs = torch.softmax(logits, dim=-1)

        idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


# Start generation with a prompt
prompt = "Alice was beginning"

start = torch.tensor(
    [[stoi[ch] for ch in prompt]],
    dtype=torch.long
)

model.eval()

with torch.no_grad():
    generated = generate(model, start, 500)

print("\nGenerated text:")
print(decode(generated[0].tolist()))

print("\nGenerated text:")
print(decode(generated[0].tolist()))