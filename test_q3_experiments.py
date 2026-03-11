import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from assignment4 import Linnaeus5Dataset
import json
import time

# Configurable autoencoder for experiments
class ConfigurableAutoencoder(nn.Module):
    def __init__(self, num_layers=3, encoding_size=64):
        super(ConfigurableAutoencoder, self).__init__()
        
        # Calculate channel sizes for encoder
        encoder_layers = []
        in_channels = 3
        spatial_size = 32
        
        for i in range(num_layers):
            out_channels = encoding_size // (2 ** (num_layers - i - 1))
            encoder_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1))
            encoder_layers.append(nn.ReLU())
            in_channels = out_channels
            spatial_size = spatial_size // 2
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Calculate channel sizes for decoder (reverse of encoder)
        decoder_layers = []
        for i in range(num_layers - 1):
            out_channels = encoding_size // (2 ** (i + 1))
            decoder_layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1))
            decoder_layers.append(nn.ReLU())
            in_channels = out_channels
        
        # Final layer to get back to 3 channels
        decoder_layers.append(nn.ConvTranspose2d(in_channels, 3, kernel_size=3, stride=2, padding=1, output_padding=1))
        decoder_layers.append(nn.Tanh())
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train_autoencoder(model, train_loader, val_loader, num_epochs=20, device='cpu', verbose=False):
    """Train autoencoder and return training history"""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        if verbose and (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    return train_losses, val_losses, model


def experiment_encoding_size(train_loader, val_loader, device):
    """Experiment a: Vary encoding size"""
    print("\n=== Experiment A: Encoding Size ===")
    encoding_sizes = [16, 32, 64, 128, 256]
    results = {'sizes': encoding_sizes, 'train_loss': [], 'val_loss': []}
    
    for size in encoding_sizes:
        print(f"Training with encoding size: {size}")
        model = ConfigurableAutoencoder(num_layers=3, encoding_size=size)
        train_losses, val_losses, _ = train_autoencoder(model, train_loader, val_loader, num_epochs=20, device=device, verbose=True)
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(encoding_sizes, results['train_loss'], 'o-', label='Training Loss', linewidth=2, markersize=8)
    plt.plot(encoding_sizes, results['val_loss'], 's-', label='Validation Loss', linewidth=2, markersize=8)
    plt.xlabel('Encoding Size', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Encoding Size', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('q3_experiment_a_encoding_size.png', dpi=300)
    print("Saved plot: q3_experiment_a_encoding_size.png")
    
    return results


def experiment_num_layers(train_loader, val_loader, device):
    """Experiment b: Vary number of convolutional layers"""
    print("\n=== Experiment B: Number of Layers ===")
    num_layers_list = [2, 3, 4]
    results = {'layers': num_layers_list, 'train_loss': [], 'val_loss': []}
    
    for layers in num_layers_list:
        print(f"Training with {layers} convolutional layers")
        model = ConfigurableAutoencoder(num_layers=layers, encoding_size=64)
        train_losses, val_losses, _ = train_autoencoder(model, train_loader, val_loader, num_epochs=20, device=device, verbose=True)
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(num_layers_list, results['train_loss'], 'o-', label='Training Loss', linewidth=2, markersize=8)
    plt.plot(num_layers_list, results['val_loss'], 's-', label='Validation Loss', linewidth=2, markersize=8)
    plt.xlabel('Number of Convolutional Layers', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Number of Layers', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(num_layers_list)
    plt.tight_layout()
    plt.savefig('q3_experiment_b_num_layers.png', dpi=300)
    print("Saved plot: q3_experiment_b_num_layers.png")
    
    return results


def experiment_num_epochs(train_loader, val_loader, device):
    """Experiment c: Vary number of training epochs"""
    print("\n=== Experiment C: Number of Epochs ===")
    max_epochs = 50
    print(f"Training for {max_epochs} epochs")
    
    model = ConfigurableAutoencoder(num_layers=3, encoding_size=64)
    train_losses, val_losses, trained_model = train_autoencoder(model, train_loader, val_loader, num_epochs=max_epochs, device=device, verbose=True)
    
    results = {
        'epochs': list(range(1, max_epochs + 1)),
        'train_loss': train_losses,
        'val_loss': val_losses
    }
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(results['epochs'], results['train_loss'], '-', label='Training Loss', linewidth=2)
    plt.plot(results['epochs'], results['val_loss'], '-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Number of Epochs', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('q3_experiment_c_num_epochs.png', dpi=300)
    print("Saved plot: q3_experiment_c_num_epochs.png")
    
    return results, trained_model


def evaluate_on_test_set(model, test_dir, device):
    """Experiment d: Evaluate best model on test set"""
    print("\n=== Experiment D: Test Set Evaluation ===")
    
    test_dataset = Linnaeus5Dataset(test_dir)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    model = model.to(device)
    model.eval()
    criterion = nn.MSELoss()
    
    test_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            test_loss += loss.item() * batch_x.size(0)
    
    test_loss /= len(test_dataset)
    print(f"Test Set Performance (MSE Loss): {test_loss:.6f}")
    
    return test_loss


def main():
    # Configuration
    train_dir = r"N:\carleton\sem_6\neural_networks\assignments\COMP4107-A4\Linnaeus 5 32X32\train"
    test_dir = r"N:\carleton\sem_6\neural_networks\assignments\COMP4107-A4\Linnaeus 5 32X32\test"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load and split dataset
    print("\nLoading dataset...")
    full_dataset = Linnaeus5Dataset(train_dir)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Run experiments
    start_time = time.time()
    
    results_a = experiment_encoding_size(train_loader, val_loader, device)
    results_b = experiment_num_layers(train_loader, val_loader, device)
    results_c, best_model = experiment_num_epochs(train_loader, val_loader, device)
    test_performance = evaluate_on_test_set(best_model, test_dir, device)
    
    elapsed_time = time.time() - start_time
    print(f"\nTotal experiment time: {elapsed_time/60:.2f} minutes")
    
    # Save all results to JSON
    all_results = {
        'experiment_a_encoding_size': results_a,
        'experiment_b_num_layers': results_b,
        'experiment_c_num_epochs': results_c,
        'test_set_performance': test_performance
    }
    
    with open('q3_experiment_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved results to: q3_experiment_results.json")
    
    # Find best configurations
    print("\n=== Best Configurations ===")
    best_encoding_idx = np.argmin(results_a['val_loss'])
    print(f"Best Encoding Size: {results_a['sizes'][best_encoding_idx]} (Val Loss: {results_a['val_loss'][best_encoding_idx]:.6f})")
    
    best_layers_idx = np.argmin(results_b['val_loss'])
    print(f"Best Number of Layers: {results_b['layers'][best_layers_idx]} (Val Loss: {results_b['val_loss'][best_layers_idx]:.6f})")
    
    best_epoch_idx = np.argmin(results_c['val_loss'])
    print(f"Best Number of Epochs: {results_c['epochs'][best_epoch_idx]} (Val Loss: {results_c['val_loss'][best_epoch_idx]:.6f})")
    
    print(f"\nTest Set Performance: {test_performance:.6f}")
    
    # Generate report template
    generate_report_template(results_a, results_b, results_c, test_performance)


def generate_report_template(results_a, results_b, results_c, test_performance):
    """Generate a report template with experiment results"""
    
    report = """COMP4107 Assignment 4 - Question 3 Experimental Results
========================================================

EXPERIMENT A: ENCODING SIZE
---------------------------
Encoding sizes tested: {encoding_sizes}

Results:
{encoding_results}

Best encoding size: {best_encoding} (Validation Loss: {best_encoding_loss:.6f})

Observations and Trends:
[TODO: Analyze how encoding size affects performance. Consider:
 - Does larger encoding preserve more information?
 - Is there a point of diminishing returns?
 - How does it affect overfitting (train vs val gap)?]


EXPERIMENT B: NUMBER OF CONVOLUTIONAL LAYERS
---------------------------------------------
Number of layers tested: {num_layers}

Results:
{layers_results}

Best number of layers: {best_layers} (Validation Loss: {best_layers_loss:.6f})

Observations and Trends:
[TODO: Analyze how network depth affects performance. Consider:
 - Does deeper network learn better representations?
 - Is there a trade-off between depth and training difficulty?
 - How does it affect the train/val performance gap?]


EXPERIMENT C: NUMBER OF TRAINING EPOCHS
----------------------------------------
Trained for {max_epochs} epochs

Best epoch: {best_epoch} (Validation Loss: {best_epoch_loss:.6f})
Final epoch performance - Train: {final_train:.6f}, Val: {final_val:.6f}

Observations and Trends:
[TODO: Analyze training dynamics. Consider:
 - At what point does the model converge?
 - Is there evidence of overfitting in later epochs?
 - What is the optimal stopping point?]


EXPERIMENT D: TEST SET EVALUATION
----------------------------------
Best model configuration used for test set evaluation:
- Number of layers: 3
- Encoding size: 64
- Training epochs: {best_epoch}

Test Set Performance (MSE Loss): {test_loss:.6f}

Comparison:
- Training Loss: {final_train:.6f}
- Validation Loss: {final_val:.6f}
- Test Loss: {test_loss:.6f}

Analysis:
[TODO: Compare test performance to train/val. Consider:
 - Does the model generalize well to unseen data?
 - Is test performance similar to validation?
 - What does this say about the model's robustness?]


OVERALL BEST MODEL PARAMETERS
------------------------------
Based on validation performance across all experiments:
- Encoding Size: {best_encoding}
- Number of Layers: {best_layers}
- Number of Epochs: {best_epoch}
- Validation Performance: {best_overall_val:.6f}
- Test Performance: {test_loss:.6f}


GENERAL OBSERVATIONS
--------------------
[TODO: Provide high-level insights about:
 1. Which hyperparameter had the most impact on performance?
 2. Were there any surprising results?
 3. What trade-offs did you observe (e.g., complexity vs performance)?
 4. Recommendations for future improvements?]

"""
    
    # Format the report
    best_encoding_idx = np.argmin(results_a['val_loss'])
    best_layers_idx = np.argmin(results_b['val_loss'])
    best_epoch_idx = np.argmin(results_c['val_loss'])
    
    encoding_results = "\n".join([
        f"  Size {size}: Train={train:.6f}, Val={val:.6f}"
        for size, train, val in zip(results_a['sizes'], results_a['train_loss'], results_a['val_loss'])
    ])
    
    layers_results = "\n".join([
        f"  {layers} layers: Train={train:.6f}, Val={val:.6f}"
        for layers, train, val in zip(results_b['layers'], results_b['train_loss'], results_b['val_loss'])
    ])
    
    report = report.format(
        encoding_sizes=results_a['sizes'],
        encoding_results=encoding_results,
        best_encoding=results_a['sizes'][best_encoding_idx],
        best_encoding_loss=results_a['val_loss'][best_encoding_idx],
        num_layers=results_b['layers'],
        layers_results=layers_results,
        best_layers=results_b['layers'][best_layers_idx],
        best_layers_loss=results_b['val_loss'][best_layers_idx],
        max_epochs=len(results_c['epochs']),
        best_epoch=results_c['epochs'][best_epoch_idx],
        best_epoch_loss=results_c['val_loss'][best_epoch_idx],
        final_train=results_c['train_loss'][-1],
        final_val=results_c['val_loss'][-1],
        test_loss=test_performance,
        best_overall_val=min(results_a['val_loss'][best_encoding_idx], 
                            results_b['val_loss'][best_layers_idx],
                            results_c['val_loss'][best_epoch_idx])
    )
    
    with open('q3_report.txt', 'w') as f:
        f.write(report)
    
    print("\nGenerated report template: q3_report.txt")
    print("Please review and complete the [TODO] sections with your analysis.")


if __name__ == "__main__":
    main()
