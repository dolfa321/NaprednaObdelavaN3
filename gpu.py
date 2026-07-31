import torch
import torch_directml


def check_gpu():
    print("=== GPU/Device Compatibility Check ===")

    # 1. Try DirectML (for AMD on Windows)
    try:
        dml_device = torch_directml.device()
        print(f"✅ DirectML device found: {torch_directml.device_name(dml_device)}")

        # Test with a small tensor
        test_tensor = torch.randn(2, 3, 256, 256).to(dml_device)
        print(f"✅ Tensor successfully moved to: {test_tensor.device}")
        print(f"✅ DirectML is working!")

        # Test a simple operation
        result = test_tensor * 2
        print(f"✅ GPU computation successful")
        return True
    except Exception as e:
        print(f"❌ DirectML failed: {e}")

    # 2. Check CUDA (for NVIDIA)
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB")
        return True

    # 3. Fallback to CPU
    print("❌ No GPU acceleration available")
    print(f"⚠️  Using CPU: {torch.get_num_threads()} threads")
    return False


def test_model_compatibility():
    print("\n=== Model Loading Test ===")

    # Try to create a simple U-Net block
    try:
        from torch import nn

        class TestBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
                self.conv2 = nn.Conv2d(32, 32, 3, padding=1)

            def forward(self, x):
                return self.conv2(self.conv1(x))

        # Get device
        device = torch_directml.device() if hasattr(torch_directml, 'device') else torch.device('cpu')

        # Create model and move to device
        model = TestBlock().to(device)
        print(f"✅ Model created and moved to {device}")

        # Test forward pass
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        output = model(dummy_input)
        print(f"✅ Forward pass successful: {output.shape}")
        return True

    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False


def check_memory():
    print("\n=== Memory/Performance Check ===")

    device = None
    if hasattr(torch_directml, 'device'):
        try:
            device = torch_directml.device()
            print(f"Device: {torch_directml.device_name(device)}")
        except:
            pass

    if device is None and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(
            f"CUDA Memory: {torch.cuda.memory_allocated() / 1024 ** 2:.1f}MB / {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}MB")

    if device:
        # Test batch size capacity
        for batch_size in [1, 2, 4, 8, 16]:
            try:
                test = torch.randn(batch_size, 3, 256, 256).to(device)
                result = test * 2
                print(f"✅ Can handle batch size {batch_size}")
            except Exception as e:
                print(f"⚠️  Failed at batch size {batch_size}: {str(e)[:50]}...")
                break


if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")

    # Main checks
    gpu_ok = check_gpu()
    model_ok = test_model_compatibility()

    if gpu_ok and model_ok:
        check_memory()
        print("\n" + "=" * 50)
        print("🎉 SUCCESS: Your system is ready for training!")
        print("=" * 50)

        # Final recommendation
        device = torch_directml.device() if hasattr(torch_directml, 'device') else 'cpu'
        print(f"\nUse this in your code:")
        print(f'device = torch_directml.device() if hasattr(torch_directml, "device") else torch.device("cpu")')
        print(f'model.to("{device}")')
    else:
        print("\n" + "=" * 50)
        print("⚠️  ISSUES DETECTED: See above for problems")
        print("=" * 50)
        print("\nTroubleshooting steps:")
        print("1. Make sure you installed: pip install torch-directml")
        print("2. Restart Python/IDE after installation")
        print("3. Update AMD drivers from amd.com")
        print("4. For DirectML issues, try: pip install torch-directml --force-reinstall")