import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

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


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

    def forward(self, x):

        outputs = [
            head(x)
            for head in self.heads
        ]

        return torch.cat(outputs, dim=-1)


# Test the model

B = 1
T = 4
C = 8

x = torch.randn(B, T, C)

model = MultiHeadAttention(
    num_heads=4,
    head_size=2
)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("Output:")
print(output)