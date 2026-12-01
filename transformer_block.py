import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# One causal attention head
class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(8, head_size, bias=False)
        self.query = nn.Linear(8, head_size, bias=False)
        self.value = nn.Linear(8, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(4, 4))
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


# Multiple attention heads
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            num_heads * head_size,
            8
        )

    def forward(self, x):

        outputs = [
            head(x)
            for head in self.heads
        ]

        output = torch.cat(outputs, dim=-1)

        return self.projection(output)


# Complete Transformer Block
class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention(
            num_heads=4,
            head_size=2
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )

        self.ln1 = nn.LayerNorm(8)
        self.ln2 = nn.LayerNorm(8)

    def forward(self, x):

        # Attention + residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward + residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


# Test the Transformer Block

B = 1
T = 4
C = 8

x = torch.randn(B, T, C)

model = TransformerBlock()

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Transformer output:")
print(output)