import torch

# Check if CUDA is available
print("CUDA Available:", torch.cuda.is_available())

# Check the current device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Current Device:", device)