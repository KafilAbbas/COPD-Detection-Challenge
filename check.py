import torch

print("--- GPU CHECK ---")
if torch.cuda.is_available():
    print(f"✅ Success! GPU Detected: {torch.cuda.get_device_name(0)}")
    print("You are ready to train neural networks!")
else:
    print("❌ Error: GPU not found. accessing CPU only.")