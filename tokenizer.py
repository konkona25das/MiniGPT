
print("MINIGPT TOKENIZER STARTED")

from pathlib import Path

# Read training data
text = Path("data/input.txt").read_text(encoding="utf-8")

# Find unique characters
chars = sorted(list(set(text)))

# Calculate vocabulary size
vocab_size = len(chars)

# Create mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# Encoding
def encode(text):
    return [stoi[ch] for ch in text]

# Decoding
def decode(numbers):
    return ''.join([itos[i] for i in numbers])

# Test tokenizer
encoded_text = encode(text)

print("\nOriginal text:")
print(text)

print("\nVocabulary:")
print(chars)

print("\nVocabulary size:")
print(vocab_size)

print("\nEncoded text:")
print(encoded_text)

print("\nDecoded text:")
print(decode(encoded_text))

print("\nTOKENIZER COMPLETED SUCCESSFULLY!")
