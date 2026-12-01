import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Model configuration
vocab_size = 0
block_size = 8
n_embd = 32
n_head = 4
n_layer = 2


# One causal attention head
class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        key = self.key(x)
        query = self.query(x)

        scores = query @ key.transpose(-2, -1)

        scores = scores * (key.shape[-1] ** -0.5)

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        value = self.value(x)

        output = weights @ value

        return output


# Multi-head attention
class MultiHeadAttention(nn.Module):

    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(n_head)
        ])

        self.projection = nn.Linear(n_embd, n_embd)

    def forward(self, x):

        outputs = [
            head(x)
            for head in self.heads
        ]

        output = torch.cat(outputs, dim=-1)

        return self.projection(output)


# Transformer block
class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()

        self.feed_forward = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd)
        )

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x


# Complete GPT model
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(n_layer)]
        )

        self.final_norm = nn.LayerNorm(n_embd)

        self.language_head = nn.Linear(
            n_embd, vocab_size
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        positions = torch.arange(T, device=idx.device)

        pos_emb = self.position_embedding(positions)

        x = token_emb + pos_emb

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)

            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss



    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond)

            logits = logits[:, -1, :]

            # Control randomness
            logits = logits / temperature

            # Keep only the top-k predictions
            values, indices = torch.topk(logits, top_k)

            filtered_logits = torch.full_like(logits, float("-inf"))
            filtered_logits.scatter_(1, indices, values)

            # Convert to probabilities
            probs = torch.softmax(filtered_logits, dim=-1)

            # Sample next character
            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx