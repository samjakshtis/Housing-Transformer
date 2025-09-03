import torch
import time

def test_device():
    """Test different devices and their performance"""
    
    # Test CPU
    print("🔍 Testing CPU...")
    device_cpu = torch.device('cpu')
    x_cpu = torch.randn(1000, 1000)
    start = time.time()
    for _ in range(100):
        y_cpu = torch.matmul(x_cpu, x_cpu)
    cpu_time = time.time() - start
    print(f"CPU time: {cpu_time:.2f}s")
    
    # Test MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        print("🔍 Testing Apple Silicon GPU (MPS)...")
        device_mps = torch.device('mps')
        x_mps = torch.randn(1000, 1000).to(device_mps)
        start = time.time()
        for _ in range(100):
            y_mps = torch.matmul(x_mps, x_mps)
        mps_time = time.time() - start
        print(f"MPS time: {mps_time:.2f}s")
        print(f"MPS speedup: {cpu_time/mps_time:.1f}x")
    else:
        print("❌ MPS not available")
    
    # Test CUDA
    if torch.cuda.is_available():
        print("🔍 Testing NVIDIA GPU (CUDA)...")
        device_cuda = torch.device('cuda')
        x_cuda = torch.randn(1000, 1000).to(device_cuda)
        start = time.time()
        for _ in range(100):
            y_cuda = torch.matmul(x_cuda, x_cuda)
        cuda_time = time.time() - start
        print(f"CUDA time: {cuda_time:.2f}s")
        print(f"CUDA speedup: {cpu_time/cuda_time:.1f}x")
        print(f"GPU: {torch.cuda.get_device_name()}")
    else:
        print("❌ CUDA not available")

if __name__ == "__main__":
    print("🚀 GPU Test for Housing Transformer")
    print("=" * 40)
    test_device()
