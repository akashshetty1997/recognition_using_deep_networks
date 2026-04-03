# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: examine_network.py
#
# Purpose:
# Task 2: Examine the trained MNIST network. Read in the trained model, print its
# structure, analyze and visualize the first convolutional layer filters, and show
# the effect of applying those filters to the first training image.
#
# Usage:
#   python src/examine_network.py
#
# What it does:
#   1. Loads the trained CNN model and prints its structure
#   2. Gets the weights of conv1 layer (10 filters, 5x5)
#   3. Prints filter weights and their shapes
#   4. Visualizes the 10 filters in a 3x4 grid
#   5. Applies the 10 filters to the first training image using cv2.filter2D
#   6. Plots the 10 filtered images

# import statements
import sys
import os
import torch
import torchvision
import matplotlib.pyplot as plt
import cv2
import numpy as np

# Project root directory (one level up from src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory paths resolved from project root
DATA_DIR    = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR  = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Add src/ to path so we can import MyNetwork from train_mnist
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
from train_mnist import MyNetwork


# Prints the full model structure and all layer names with shapes
def print_model_structure(model):
    print('========================================')
    print('Model Structure:')
    print('========================================')
    print(model)
    print('\n========================================')
    print('Model Parameters:')
    print('========================================')
    for name, param in model.named_parameters():
        print(f'  {name}: {param.shape}')
    print()


# Visualizes the 10 filters of the first convolutional layer in a 3x4 grid
def visualize_first_layer_filters(model, save_path):
    # Get weights of conv1: shape [10, 1, 5, 5] (10 filters, 1 channel, 5x5)
    weights = model.conv1.weight.data

    print(f'First layer (conv1) weight shape: {weights.shape}')
    print(f'Number of filters: {weights.shape[0]}')
    print(f'Filter size: {weights.shape[2]}x{weights.shape[3]}\n')

    # Print each filter's weights
    for i in range(weights.shape[0]):
        print(f'Filter {i}:')
        print(weights[i, 0].cpu().numpy())
        print()

    # === Visualize in a 3x4 grid (10 filters + 2 empty slots) ===

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))

    for i in range(12):
        row, col = i // 4, i % 4
        if i < 10:
            filter_img = weights[i, 0].cpu().numpy()
            axes[row][col].imshow(filter_img, cmap='gray')
            axes[row][col].set_title(f'Filter {i}', fontsize=10)
        else:
            # Hide empty subplots
            axes[row][col].set_visible(False)
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])

    plt.suptitle('Conv1 Filters (10 filters, 5x5)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved filter visualization to {save_path}\n')


# Applies the 10 conv1 filters to the first training image using cv2.filter2D
def show_filter_effects(model, train_loader, save_path):
    # Get the first training example
    examples = enumerate(train_loader)
    batch_idx, (data, targets) = next(examples)
    first_image = data[0][0].numpy()  # Shape: [28, 28]

    print(f'First training image label: {targets[0].item()}')
    print(f'Image shape: {first_image.shape}\n')

    # Get filter weights (disable gradient tracking)
    with torch.no_grad():
        weights = model.conv1.weight.data

    # === Apply each filter and plot results ===

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))

    # First subplot: original image
    axes[0][0].imshow(first_image, cmap='gray')
    axes[0][0].set_title('Original', fontsize=10)
    axes[0][0].set_xticks([])
    axes[0][0].set_yticks([])

    # Apply each of the 10 filters using OpenCV filter2D
    for i in range(10):
        row, col = (i + 1) // 4, (i + 1) % 4
        kernel = weights[i, 0].cpu().numpy()
        filtered = cv2.filter2D(first_image, -1, kernel)
        axes[row][col].imshow(filtered, cmap='gray')
        axes[row][col].set_title(f'Filter {i}', fontsize=10)
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])

    # Hide the last empty subplot
    axes[2][3].set_visible(False)

    plt.suptitle('Effect of Conv1 Filters on First Training Image', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved filter effects to {save_path}\n')


# Main function: loads trained model, analyzes and visualizes its filters
def main(argv):

    # === Step 1: Setup device ===

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}\n')

    # === Step 2: Load trained model and print structure ===

    model_path = os.path.join(MODELS_DIR, 'mnist_cnn.pth')
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f'Loaded model from {model_path}\n')

    print_model_structure(model)

    # === Step 3: Visualize first layer filters ===

    print('Analyzing first convolutional layer (conv1)...\n')
    visualize_first_layer_filters(model, save_path=os.path.join(RESULTS_DIR, 'conv1_filters.png'))

    # === Step 4: Load training data and show filter effects ===

    print('Applying filters to first training image...\n')

    train_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(DATA_DIR, train=True, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=1, shuffle=False)

    show_filter_effects(model, train_loader, save_path=os.path.join(RESULTS_DIR, 'conv1_filter_results.png'))

    print('========================================')
    print('Network examination complete!')
    print('========================================')

    return


if __name__ == "__main__":
    main(sys.argv)