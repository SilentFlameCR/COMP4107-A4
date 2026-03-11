# COMP4107 - Assignment 4
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import os
from PIL import Image
import torchvision.transforms as transforms

# PyTorch dataset for the Linnaeus 5 dataset
class Linnaeus5Dataset(torch.utils.data.Dataset):

  def __init__(self, dataset_directory):
    # dataset_directory is the full path to the directory containing the dataset
    self.dataset_directory = dataset_directory
    self.image_paths = []
    
    # Walk through the directory and collect all image paths
    for root, dirs, files in os.walk(dataset_directory):
      for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
          self.image_paths.append(os.path.join(root, file))
    
    # Define preprocessing transforms: convert to tensor and normalize
    # Normalize to [0, 1] range and then standardize with ImageNet stats
    self.transform = transforms.Compose([
      transforms.ToTensor(),  # Converts to [0, 1] and changes to CxHxW
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Return nothing    

  def __len__(self):
    # num_samples is the total number of samples in the dataset
    num_samples = len(self.image_paths)
    return num_samples


  def __getitem__(self, index):
    # index is the index of the sample to be retrieved
    
    # Load the image
    img_path = self.image_paths[index]
    image = Image.open(img_path).convert('RGB')
    
    # Apply preprocessing transforms
    x = self.transform(image)
    
    # x is one sample of data
    # y is the same sample of data
    y = x
    return x, y


# CNN Autoencoder model class
class CNNAutoencoder(nn.Module):
  def __init__(self):
    super(CNNAutoencoder, self).__init__()
    
    # Encoder: Conv2d layers to compress the image
    # Input: 3x32x32
    self.encoder = nn.Sequential(
      nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # 16x16x16
      nn.ReLU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 32x8x8
      nn.ReLU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 64x4x4
      nn.ReLU()
    )
    
    # Decoder: ConvTranspose2d layers to reconstruct the image
    self.decoder = nn.Sequential(
      nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # 32x8x8
      nn.ReLU(),
      nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1), # 16x16x16
      nn.ReLU(),
      nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # 3x32x32
      nn.Tanh()  # Output in range similar to normalized input
    )
  
  def forward(self, x):
    encoded = self.encoder(x)
    decoded = self.decoder(encoded)
    return decoded


# A function that creates a cnn autoencoder model for images from the Linnaeus 5 dataset
def linnaeus5_autoencoder(training_data_directory):
  # training_data_directory is the path to a directory containing the training data
  
  # Set device
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  
  # Load the full dataset
  full_dataset = Linnaeus5Dataset(training_data_directory)
  
  # Split into training and validation sets (80/20 split)
  train_size = int(0.8 * len(full_dataset))
  val_size = len(full_dataset) - train_size
  train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
  
  # Create data loaders
  train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
  val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
  
  # Initialize model
  model = CNNAutoencoder().to(device)
  
  # Loss function and optimizer
  criterion = nn.MSELoss()
  optimizer = optim.Adam(model.parameters(), lr=0.001)
  
  # Training parameters
  num_epochs = 20
  
  # Training loop
  for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    
    for batch_x, batch_y in train_loader:
      batch_x = batch_x.to(device)
      batch_y = batch_y.to(device)
      
      # Forward pass
      outputs = model(batch_x)
      loss = criterion(outputs, batch_y)
      
      # Backward pass and optimization
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      
      train_loss += loss.item() * batch_x.size(0)
    
    train_loss /= len(train_dataset)
  
  # Evaluate on training set
  model.eval()
  training_performance = 0.0
  with torch.no_grad():
    for batch_x, batch_y in train_loader:
      batch_x = batch_x.to(device)
      batch_y = batch_y.to(device)
      outputs = model(batch_x)
      loss = criterion(outputs, batch_y)
      training_performance += loss.item() * batch_x.size(0)
  training_performance /= len(train_dataset)
  
  # Evaluate on validation set
  validation_performance = 0.0
  with torch.no_grad():
    for batch_x, batch_y in val_loader:
      batch_x = batch_x.to(device)
      batch_y = batch_y.to(device)
      outputs = model(batch_x)
      loss = criterion(outputs, batch_y)
      validation_performance += loss.item() * batch_x.size(0)
  validation_performance /= len(val_dataset)
  
  # Move model back to CPU for return
  model = model.cpu()

  # model is a trained cnn autoencoder model for this task
  # training_performance is the performance of the model on the training set
  # validation_performance is the performance of the model on the validation set
  return model, training_performance, validation_performance
