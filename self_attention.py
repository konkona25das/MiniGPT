import torch
import torch.nn as nn
import torch.nn.functional as F

# Make results reproducible
torch.manual_seed(42)

# Batch size, sequence length, embedding size
B = 1
T = 4
C = 8

# Create sample input
x = torch.randn(B, T, C)

print("Input shape:", x.shape)

# Create Query, Key and Value layers
query_layer = nn.Linear(C, C, bias=False)
key_layer = nn.Linear(C, C, bias=False)
value_layer = nn.Linear(C, C, bias=False)

# Calculate Query, Key and Value
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Calculate attention scores
scores = Q @ K.transpose(-2, -1)

# Scale the scores
scores = scores / (C ** 0.5)

# Create a lower triangular mask
mask = torch.tril(torch.ones(T, T))

# Prevent looking at future tokens
scores = scores.masked_fill(mask == 0, float('-inf'))

# Convert scores into probabilities
weights = F.softmax(scores, dim=-1)

# Combine values using attention weights
output = weights @ V

print("Query shape:", Q.shape)
print("Key shape:", K.shape)
print("Value shape:", V.shape)
print("Attention weights:")
print(weights)
print("Output shape:", output.shape)