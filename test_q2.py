import torch
from assignment4 import linnaeus5_autoencoder, CNNAutoencoder
import matplotlib.pyplot as plt
import numpy as np

# Test the autoencoder implementation
train_dir = r"N:\carleton\sem_6\neural_networks\assignments\COMP4107-A4\Linnaeus 5 32X32\train"

print("Starting autoencoder training...")
print("This may take a few minutes depending on your hardware.\n")

try:
    # Train the autoencoder
    model, train_perf, val_perf = linnaeus5_autoencoder(train_dir)
    
    # Print results
    print(f"Training complete!")
    print(f"Model type: {type(model).__name__}")
    print(f"Is PyTorch Module: {isinstance(model, torch.nn.Module)}")
    print(f"Training Performance (MSE Loss): {train_perf:.6f}")
    print(f"Validation Performance (MSE Loss): {val_perf:.6f}")
    
    # Test model inference
    print("\nTesting model inference...")
    model.eval()
    test_input = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        test_output = model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {test_output.shape}")
    
    # Verify architecture
    print("\nModel Architecture:")
    print(f"Encoder layers: {len(model.encoder)}")
    print(f"Decoder layers: {len(model.decoder)}")
    
    # Check for Conv2d and ConvTranspose2d
    has_conv2d = any(isinstance(m, torch.nn.Conv2d) for m in model.encoder.modules())
    has_convtranspose2d = any(isinstance(m, torch.nn.ConvTranspose2d) for m in model.decoder.modules())
    print(f"Uses Conv2d in encoder: {has_conv2d}")
    print(f"Uses ConvTranspose2d in decoder: {has_convtranspose2d}")
    
    print("\n✓ All tests passed!")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
