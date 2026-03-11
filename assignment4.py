# Name this file assignment4.py when you submit
import torch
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


# A function that creates a cnn autoencoder model for images from the Linnaeus 5 dataset
def linnaeus5_autoencoder(training_data_directory):
  # training_data_directory is the path to a directory containing the training data

  # model is a trained cnn autoencoder model for this task
  # training_performance is the performance of the model on the training set
  # validation_performance is the performance of the model on the validation set
  return model, training_performance, validation_performance
