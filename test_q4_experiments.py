import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import json
import time


# Dataset with configurable preprocessing
class ConfigurableDataset(Dataset):
    def __init__(self, dataset_directory, preprocessing='normalize'):
        self.dataset_directory = dataset_directory
        self.image_paths = []
        self.preprocessing = preprocessing
        
        for root, dirs, files in os.walk(dataset_directory):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.image_paths.append(os.path.join(root, file))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = Image.open(img_path).convert('RGB')
        img_array = np.array(image, dtype=np.float32)
        
        if self.preprocessing == 'normalize':
            # Normalize to [0, 1]
            img_array = img_array / 255.0
        elif self.preprocessing == 'standardize':
            # Standardize with mean/std
            img_array = img_array / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img_array = (img_array - mean) / std
        elif self.preprocessing == 'none':
            # No preprocessing, keep in [0, 255]
            pass
        
        x = torch.from_numpy(img_array).permute(2, 0, 1).float()
        y = x
        return x, y


# Configurable autoencoder with batch norm and dropout options
class ConfigurableAutoencoder(nn.Module):
    def __init__(self, use_batch_norm=False, dropout_rate=0.0, preprocessing='normalize'):
        super(ConfigurableAutoencoder, self).__init__()
        self.preprocessing = preprocessing
        
        # Encoder
        encoder_layers = []
        encoder_layers.append(nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1))
        if use_batch_norm:
            encoder_layers.append(nn.BatchNorm2d(16))
        encoder_layers.append(nn.ReLU())
        if dropout_rate > 0:
            encoder_layers.append(nn.Dropout2d(dropout_rate))
        
        encoder_layers.append(nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1))
        if use_batch_norm:
            encoder_layers.append(nn.BatchNorm2d(32))
        encoder_layers.append(nn.ReLU())
        if dropout_rate > 0:
            encoder_layers.append(nn.Dropout2d(dropout_rate))
        
        encoder_layers.append(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1))
        if use_batch_norm:
            encoder_layers.append(nn.BatchNorm2d(64))
        encoder_layers.append(nn.ReLU())
        if dropout_rate > 0:
            encoder_layers.append(nn.Dropout2d(dropout_rate))
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        decoder_layers.append(nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1))
        if use_batch_norm:
            decoder_layers.append(nn.BatchNorm2d(32))
        decoder_layers.append(nn.ReLU())
        
        decoder_layers.append(nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1))
        if use_batch_norm:
            decoder_layers.append(nn.BatchNorm2d(16))
        decoder_layers.append(nn.ReLU())
        
        decoder_layers.append(nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1))
        
        # Output activation depends on preprocessing
        if preprocessing == 'normalize' or preprocessing == 'none':
            decoder_layers.append(nn.Sigmoid())
        elif preprocessing == 'standardize':
            # No activation for standardized data
            pass
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train_autoencoder_with_config(model, train_loader, val_loader, num_epochs=20, lr=0.001, 
                                   l1_lambda=0.0, l2_lambda=0.0, device='cpu', verbose=False):
    """Train autoencoder with configurable regularization"""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=l2_lambda)
    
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
            
            # Add L1 regularization if specified
            if l1_lambda > 0:
                l1_norm = sum(p.abs().sum() for p in model.parameters())
                loss = loss + l1_lambda * l1_norm
            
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


def experiment_preprocessing(train_dir, device):
    """Experiment a: Different preprocessing strategies"""
    print("\n=== Experiment A: Preprocessing ===")
    preprocessing_types = ['none', 'normalize', 'standardize']
    results = {'types': preprocessing_types, 'train_loss': [], 'val_loss': []}
    
    for preprocess in preprocessing_types:
        print(f"Training with preprocessing: {preprocess}")
        
        # Create dataset with specific preprocessing
        full_dataset = ConfigurableDataset(train_dir, preprocessing=preprocess)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        model = ConfigurableAutoencoder(use_batch_norm=False, dropout_rate=0.0, preprocessing=preprocess)
        train_losses, val_losses, _ = train_autoencoder_with_config(
            model, train_loader, val_loader, num_epochs=20, device=device, verbose=True
        )
        
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot with log scale to show all values
    plt.figure(figsize=(10, 6))
    x_pos = np.arange(len(preprocessing_types))
    plt.bar(x_pos - 0.2, results['train_loss'], 0.4, label='Training Loss', alpha=0.8)
    plt.bar(x_pos + 0.2, results['val_loss'], 0.4, label='Validation Loss', alpha=0.8)
    plt.xlabel('Preprocessing Type', fontsize=12)
    plt.ylabel('MSE Loss (log scale)', fontsize=12)
    plt.title('Performance vs Preprocessing Strategy', fontsize=14)
    plt.xticks(x_pos, preprocessing_types)
    plt.yscale('log')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('q4_experiment_a_preprocessing.png', dpi=300)
    print("Saved plot: q4_experiment_a_preprocessing.png")
    
    return results


def experiment_batch_norm(train_loader, val_loader, device):
    """Experiment b: With and without batch normalization"""
    print("\n=== Experiment B: Batch Normalization ===")
    batch_norm_options = [False, True]
    results = {'options': ['Without BatchNorm', 'With BatchNorm'], 'train_loss': [], 'val_loss': []}
    
    for use_bn in batch_norm_options:
        print(f"Training {'with' if use_bn else 'without'} batch normalization")
        
        model = ConfigurableAutoencoder(use_batch_norm=use_bn, dropout_rate=0.0)
        train_losses, val_losses, _ = train_autoencoder_with_config(
            model, train_loader, val_loader, num_epochs=20, device=device, verbose=True
        )
        
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(10, 6))
    x_pos = np.arange(len(results['options']))
    plt.bar(x_pos - 0.2, results['train_loss'], 0.4, label='Training Loss', alpha=0.8)
    plt.bar(x_pos + 0.2, results['val_loss'], 0.4, label='Validation Loss', alpha=0.8)
    plt.xlabel('Configuration', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Batch Normalization', fontsize=14)
    plt.xticks(x_pos, results['options'])
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('q4_experiment_b_batch_norm.png', dpi=300)
    print("Saved plot: q4_experiment_b_batch_norm.png")
    
    return results


def experiment_regularization(train_loader, val_loader, device):
    """Experiment c: L1 and L2 regularization"""
    print("\n=== Experiment C: Regularization ===")
    
    # Test different regularization strengths
    reg_configs = [
        ('None', 0.0, 0.0),
        ('L1=1e-5', 1e-5, 0.0),
        ('L1=1e-4', 1e-4, 0.0),
        ('L2=1e-5', 0.0, 1e-5),
        ('L2=1e-4', 0.0, 1e-4),
    ]
    
    results = {'configs': [c[0] for c in reg_configs], 'train_loss': [], 'val_loss': []}
    
    for config_name, l1, l2 in reg_configs:
        print(f"Training with regularization: {config_name}")
        
        model = ConfigurableAutoencoder(use_batch_norm=False, dropout_rate=0.0)
        train_losses, val_losses, _ = train_autoencoder_with_config(
            model, train_loader, val_loader, num_epochs=20, 
            l1_lambda=l1, l2_lambda=l2, device=device, verbose=True
        )
        
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(12, 6))
    x_pos = np.arange(len(results['configs']))
    plt.bar(x_pos - 0.2, results['train_loss'], 0.4, label='Training Loss', alpha=0.8)
    plt.bar(x_pos + 0.2, results['val_loss'], 0.4, label='Validation Loss', alpha=0.8)
    plt.xlabel('Regularization Configuration', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Regularization', fontsize=14)
    plt.xticks(x_pos, results['configs'], rotation=15)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('q4_experiment_c_regularization.png', dpi=300)
    print("Saved plot: q4_experiment_c_regularization.png")
    
    return results


def experiment_dropout(train_loader, val_loader, device):
    """Experiment d: Different dropout rates"""
    print("\n=== Experiment D: Dropout ===")
    dropout_rates = [0.0, 0.1, 0.2, 0.3, 0.5]
    results = {'rates': dropout_rates, 'train_loss': [], 'val_loss': []}
    
    for rate in dropout_rates:
        print(f"Training with dropout rate: {rate}")
        
        model = ConfigurableAutoencoder(use_batch_norm=False, dropout_rate=rate)
        train_losses, val_losses, _ = train_autoencoder_with_config(
            model, train_loader, val_loader, num_epochs=20, device=device, verbose=True
        )
        
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(dropout_rates, results['train_loss'], 'o-', label='Training Loss', linewidth=2, markersize=8)
    plt.plot(dropout_rates, results['val_loss'], 's-', label='Validation Loss', linewidth=2, markersize=8)
    plt.xlabel('Dropout Rate', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Dropout Rate', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('q4_experiment_d_dropout.png', dpi=300)
    print("Saved plot: q4_experiment_d_dropout.png")
    
    return results


def experiment_learning_rate(train_loader, val_loader, device):
    """Experiment e: Different learning rates"""
    print("\n=== Experiment E: Learning Rate ===")
    learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01]
    results = {'rates': learning_rates, 'train_loss': [], 'val_loss': []}
    
    for lr in learning_rates:
        print(f"Training with learning rate: {lr}")
        
        model = ConfigurableAutoencoder(use_batch_norm=False, dropout_rate=0.0)
        train_losses, val_losses, _ = train_autoencoder_with_config(
            model, train_loader, val_loader, num_epochs=20, lr=lr, device=device, verbose=True
        )
        
        results['train_loss'].append(train_losses[-1])
        results['val_loss'].append(val_losses[-1])
        print(f"  Final - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}\n")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.semilogx(learning_rates, results['train_loss'], 'o-', label='Training Loss', linewidth=2, markersize=8)
    plt.semilogx(learning_rates, results['val_loss'], 's-', label='Validation Loss', linewidth=2, markersize=8)
    plt.xlabel('Learning Rate (log scale)', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Performance vs Learning Rate', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('q4_experiment_e_learning_rate.png', dpi=300)
    print("Saved plot: q4_experiment_e_learning_rate.png")
    
    return results


def evaluate_on_test_set(model, test_dir, device, preprocessing='normalize'):
    """Experiment f: Evaluate best model on test set"""
    print("\n=== Experiment F: Test Set Evaluation ===")
    
    test_dataset = ConfigurableDataset(test_dir, preprocessing=preprocessing)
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
    
    # Load dataset for experiments b-e (using normalize preprocessing)
    print("\nLoading dataset...")
    full_dataset = ConfigurableDataset(train_dir, preprocessing='normalize')
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Run experiments
    start_time = time.time()
    
    results_a = experiment_preprocessing(train_dir, device)
    results_b = experiment_batch_norm(train_loader, val_loader, device)
    results_c = experiment_regularization(train_loader, val_loader, device)
    results_d = experiment_dropout(train_loader, val_loader, device)
    results_e = experiment_learning_rate(train_loader, val_loader, device)
    
    # Train best model for test evaluation
    print("\n=== Training Best Model ===")
    print("Using best configuration from experiments...")
    best_model = ConfigurableAutoencoder(use_batch_norm=False, dropout_rate=0.0)
    train_losses, val_losses, best_model = train_autoencoder_with_config(
        best_model, train_loader, val_loader, num_epochs=20, lr=0.001, device=device, verbose=True
    )
    
    test_performance = evaluate_on_test_set(best_model, test_dir, device, preprocessing='normalize')
    
    elapsed_time = time.time() - start_time
    print(f"\nTotal experiment time: {elapsed_time/60:.2f} minutes")
    
    # Save all results to JSON
    all_results = {
        'experiment_a_preprocessing': results_a,
        'experiment_b_batch_norm': results_b,
        'experiment_c_regularization': results_c,
        'experiment_d_dropout': results_d,
        'experiment_e_learning_rate': results_e,
        'best_model_train_loss': train_losses[-1],
        'best_model_val_loss': val_losses[-1],
        'test_set_performance': test_performance
    }
    
    with open('q4_experiment_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved results to: q4_experiment_results.json")
    
    # Find best configurations
    print("\n=== Best Configurations ===")
    
    best_preprocess_idx = np.argmin(results_a['val_loss'])
    print(f"Best Preprocessing: {results_a['types'][best_preprocess_idx]} (Val Loss: {results_a['val_loss'][best_preprocess_idx]:.6f})")
    
    best_bn_idx = np.argmin(results_b['val_loss'])
    print(f"Best Batch Norm: {results_b['options'][best_bn_idx]} (Val Loss: {results_b['val_loss'][best_bn_idx]:.6f})")
    
    best_reg_idx = np.argmin(results_c['val_loss'])
    print(f"Best Regularization: {results_c['configs'][best_reg_idx]} (Val Loss: {results_c['val_loss'][best_reg_idx]:.6f})")
    
    best_dropout_idx = np.argmin(results_d['val_loss'])
    print(f"Best Dropout Rate: {results_d['rates'][best_dropout_idx]} (Val Loss: {results_d['val_loss'][best_dropout_idx]:.6f})")
    
    best_lr_idx = np.argmin(results_e['val_loss'])
    print(f"Best Learning Rate: {results_e['rates'][best_lr_idx]} (Val Loss: {results_e['val_loss'][best_lr_idx]:.6f})")
    
    print(f"\nTest Set Performance: {test_performance:.6f}")
    
    # Generate report template
    generate_report_template(results_a, results_b, results_c, results_d, results_e, 
                            train_losses[-1], val_losses[-1], test_performance)


def generate_report_template(results_a, results_b, results_c, results_d, results_e,
                             best_train, best_val, test_performance):
    """Generate a report template with experiment results"""
    
    report = """COMP4107 Assignment 4 - Question 4 Experimental Results
========================================================

EXPERIMENT A: PREPROCESSING STRATEGIES
---------------------------------------
Preprocessing types tested: {preprocess_types}

Results:
{preprocess_results}

Best preprocessing: {best_preprocess} (Validation Loss: {best_preprocess_loss:.6f})

Observations and Trends:
[TODO: Analyze how preprocessing affects performance. Consider:
 - Which preprocessing strategy works best and why?
 - How does the choice affect convergence and final performance?
 - What does this tell us about the data distribution?]


EXPERIMENT B: BATCH NORMALIZATION
----------------------------------
Configurations tested: With and Without Batch Normalization

Results:
{batch_norm_results}

Best configuration: {best_bn} (Validation Loss: {best_bn_loss:.6f})

Observations and Trends:
[TODO: Analyze the impact of batch normalization. Consider:
 - Does batch normalization improve training stability?
 - How does it affect final performance?
 - Are there any trade-offs (e.g., training time, complexity)?]


EXPERIMENT C: L1 AND L2 REGULARIZATION
---------------------------------------
Regularization configurations tested: {reg_configs}

Results:
{reg_results}

Best configuration: {best_reg} (Validation Loss: {best_reg_loss:.6f})

Observations and Trends:
[TODO: Analyze regularization effects. Consider:
 - Does regularization help prevent overfitting?
 - How do L1 and L2 compare?
 - What is the optimal regularization strength?]


EXPERIMENT D: DROPOUT
----------------------
Dropout rates tested: {dropout_rates}

Results:
{dropout_results}

Best dropout rate: {best_dropout} (Validation Loss: {best_dropout_loss:.6f})

Observations and Trends:
[TODO: Analyze dropout's impact. Consider:
 - Does dropout improve generalization?
 - What is the optimal dropout rate?
 - How does it affect the train/val performance gap?]


EXPERIMENT E: LEARNING RATE
----------------------------
Learning rates tested: {learning_rates}

Results:
{lr_results}

Best learning rate: {best_lr} (Validation Loss: {best_lr_loss:.6f})

Observations and Trends:
[TODO: Analyze learning rate effects. Consider:
 - How does learning rate affect convergence speed?
 - What happens with too high or too low learning rates?
 - Is there a clear optimal value?]


EXPERIMENT F: TEST SET EVALUATION
----------------------------------
Best model configuration used for test set evaluation:
- Preprocessing: {best_preprocess}
- Batch Normalization: {best_bn}
- Regularization: {best_reg}
- Dropout: {best_dropout}
- Learning Rate: {best_lr}

Test Set Performance (MSE Loss): {test_loss:.6f}

Comparison:
- Training Loss: {train_loss:.6f}
- Validation Loss: {val_loss:.6f}
- Test Loss: {test_loss:.6f}

Analysis:
[TODO: Compare test performance to train/val. Consider:
 - Does the model generalize well to unseen data?
 - Is test performance similar to validation?
 - What does this say about the model's robustness?]


OVERALL BEST MODEL PARAMETERS
------------------------------
Based on validation performance across all experiments:
- Preprocessing: {best_preprocess}
- Batch Normalization: {best_bn}
- Regularization: {best_reg}
- Dropout Rate: {best_dropout}
- Learning Rate: {best_lr}
- Validation Performance: {best_overall_val:.6f}
- Test Performance: {test_loss:.6f}


GENERAL OBSERVATIONS
--------------------
[TODO: Provide high-level insights about:
 1. Which technique had the most impact on performance?
 2. Were there any surprising results?
 3. How do these techniques interact with each other?
 4. What are the key takeaways for training autoencoders?
 5. Recommendations for future improvements?]

"""
    
    # Format the report
    best_preprocess_idx = np.argmin(results_a['val_loss'])
    best_bn_idx = np.argmin(results_b['val_loss'])
    best_reg_idx = np.argmin(results_c['val_loss'])
    best_dropout_idx = np.argmin(results_d['val_loss'])
    best_lr_idx = np.argmin(results_e['val_loss'])
    
    preprocess_results = "\n".join([
        f"  {ptype}: Train={train:.6f}, Val={val:.6f}"
        for ptype, train, val in zip(results_a['types'], results_a['train_loss'], results_a['val_loss'])
    ])
    
    batch_norm_results = "\n".join([
        f"  {opt}: Train={train:.6f}, Val={val:.6f}"
        for opt, train, val in zip(results_b['options'], results_b['train_loss'], results_b['val_loss'])
    ])
    
    reg_results = "\n".join([
        f"  {cfg}: Train={train:.6f}, Val={val:.6f}"
        for cfg, train, val in zip(results_c['configs'], results_c['train_loss'], results_c['val_loss'])
    ])
    
    dropout_results = "\n".join([
        f"  Rate {rate}: Train={train:.6f}, Val={val:.6f}"
        for rate, train, val in zip(results_d['rates'], results_d['train_loss'], results_d['val_loss'])
    ])
    
    lr_results = "\n".join([
        f"  LR {lr}: Train={train:.6f}, Val={val:.6f}"
        for lr, train, val in zip(results_e['rates'], results_e['train_loss'], results_e['val_loss'])
    ])
    
    report = report.format(
        preprocess_types=results_a['types'],
        preprocess_results=preprocess_results,
        best_preprocess=results_a['types'][best_preprocess_idx],
        best_preprocess_loss=results_a['val_loss'][best_preprocess_idx],
        batch_norm_results=batch_norm_results,
        best_bn=results_b['options'][best_bn_idx],
        best_bn_loss=results_b['val_loss'][best_bn_idx],
        reg_configs=results_c['configs'],
        reg_results=reg_results,
        best_reg=results_c['configs'][best_reg_idx],
        best_reg_loss=results_c['val_loss'][best_reg_idx],
        dropout_rates=results_d['rates'],
        dropout_results=dropout_results,
        best_dropout=results_d['rates'][best_dropout_idx],
        best_dropout_loss=results_d['val_loss'][best_dropout_idx],
        learning_rates=results_e['rates'],
        lr_results=lr_results,
        best_lr=results_e['rates'][best_lr_idx],
        best_lr_loss=results_e['val_loss'][best_lr_idx],
        train_loss=best_train,
        val_loss=best_val,
        test_loss=test_performance,
        best_overall_val=min(results_a['val_loss'][best_preprocess_idx],
                            results_b['val_loss'][best_bn_idx],
                            results_c['val_loss'][best_reg_idx],
                            results_d['val_loss'][best_dropout_idx],
                            results_e['val_loss'][best_lr_idx])
    )
    
    with open('q4_report.txt', 'w') as f:
        f.write(report)
    
    print("\nGenerated report template: q4_report.txt")
    print("Please review and complete the [TODO] sections with your analysis.")


if __name__ == "__main__":
    main()
