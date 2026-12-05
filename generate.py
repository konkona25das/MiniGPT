import torch
import gpt_model
from gpt_model import GPTLanguageModel

# Load the saved model
checkpoint = torch.load(
    "mini_gpt_checkpoint.pth",
    map_location="cpu",
    weights_only=False
)

# Restore model settings
gpt_model.vocab_size = checkpoint["vocab_size"]
gpt_model.block_size = checkpoint["block_size"]
gpt_model.n_embd = checkpoint["n_embd"]
gpt_model.n_head = checkpoint["n_head"]
gpt_model.n_layer = checkpoint["n_layer"]

print("Model class:", GPTLanguageModel)
print("Generate method exists:", hasattr(GPTLanguageModel, "generate"))
print("Loaded from:", gpt_model.__file__)
# Recreate the model
model = GPTLanguageModel()

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = "Alice was beginning"

print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("Prompt:", prompt if 'prompt' in globals() else "Not set yet")

# Restore tokenizer
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

# Convert numbers back to characters
def decode(numbers):
    return "".join([itos[i] for i in numbers])

# Generate text


start = torch.tensor(
    [[stoi[ch] for ch in prompt]],
    dtype=torch.long
)

with torch.no_grad():
    generated = model.generate(
    start,
    max_new_tokens=500,
    temperature= 0.8,
    top_k=20
)

print("\nGenerated text:")
print(decode(generated[0].tolist()))