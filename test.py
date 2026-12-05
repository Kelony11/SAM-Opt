import torch

print(f"PyTorch Version: {torch.__version__}")
print(f"ROCm / HIP Version: {torch.version.hip}")
print(f"GPU Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    print(f"Device Count: {device_count}")
    
    for i in range(device_count):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
        
    # Test allocating and computing a tensor on the GPU
    device = torch.device("cuda:0")
    x = torch.rand(1000, 1000, device=device)
    y = torch.matmul(x, x)
    print(f"Test Tensor Device: {y.device}")
    print("Success: PyTorch is actively using the AMD GPU.")
else:
    print("Error: PyTorch cannot detect the AMD GPU.")
