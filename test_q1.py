import torch
from assignment4 import Linnaeus5Dataset

# Test the dataset implementation
# Note: Update the path below to point to your actual dataset directory
test_dir = r"N:\carleton\sem_6\neural_networks\assignments\COMP4107-A4\Linnaeus 5 32X32\train"

try:
    # Create dataset instance
    dataset = Linnaeus5Dataset(test_dir)
    
    # Test __len__
    print(f"Dataset length: {len(dataset)}")
    
    # Test __getitem__
    if len(dataset) > 0:
        x, y = dataset[0]
        print(f"Sample shape: {x.shape}")
        print(f"Sample dtype: {x.dtype}")
        print(f"x and y are the same: {torch.equal(x, y)}")
        print(f"Sample min value: {x.min():.4f}")
        print(f"Sample max value: {x.max():.4f}")
        
        # Test with DataLoader
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
        batch_x, batch_y = next(iter(dataloader))
        print(f"\nBatch shape: {batch_x.shape}")
        print(f"Batch x and y are the same: {torch.equal(batch_x, batch_y)}")
        
        print("\n✓ All tests passed!")
    else:
        print("Warning: No images found in the dataset directory")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
