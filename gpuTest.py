import torch
import time

# Check if CUDA is available
print("CUDA Available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Current Device:", device)

# Simple matrix multiplication to test GPU
if torch.cuda.is_available():
    print("\nRunning GPU test...")
    
    # Create two matrices
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    
    # Time the multiplication
    torch.cuda.synchronize()
    start = time.time()
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"Matrix multiplication (1024x1024): {elapsed:.4f}s")
