
# 1. Read the dataset
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Find all unique characters
chars = sorted(list(set(text)))

# 3. Count vocabulary
vocab_size = len(chars)

print("Vocabulary size:", vocab_size)

# 4. Create character-to-integer mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# 5. Create integer-to-character mapping
itos = {i: ch for i, ch in enumerate(chars)}

# 6. Encoder
def encode(s):
    return [stoi[c] for c in s]

# 7. Decoder
def decode(numbers):
    return ''.join([itos[i] for i in numbers])

# 8. Test
sample = "First Citizen"

encoded = encode(sample)
decoded = decode(encoded)

print("Original text:", sample)
print("Encoded text:", encoded)
print("Decoded text:", decoded)
