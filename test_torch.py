
import torch

# Check PyTorch version
print("PyTorch version:", torch.__version__)

# Create a tensor
x = torch.rand(5, 3)

print("\nRandom tensor:")
print(x)

# Check CPU availability
print("\nUsing CPU:", x.device)

# Check CUDA availability
print("CUDA available:", torch.cuda.is_available())
