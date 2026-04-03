# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: test_handwritten.py
#
# Purpose:
# Task 1f: Test the trained MNIST network on custom handwritten digit images.
# Reads images from handwritten_digits/ folder, preprocesses them to match
# MNIST format (28x28, white on black, normalized), and runs through the network.
#
# Usage:
#   python src/test_handwritten.py
#
# What it does:
#   1. Loads the trained CNN model from models/mnist_cnn.pth
#   2. Reads each image from handwritten_digits/ folder
#   3. Converts to grayscale, resizes to 28x28, inverts if needed
#   4. Normalizes to match MNIST statistics
#   5. Runs through network and prints/plots predictions
#
# Image preparation:
#   - Write digits 0-9 on white paper with thick marker/sharpie
#   - Crop each digit to its own square image
#   - Save as 0.png, 1.png, ..., 9.png in handwritten_digits/

# import statements
import sys
import os
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import cv2
import numpy as np

# Project root directory (one level up from src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory paths resolved from project root
MODELS_DIR          = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR         = os.path.join(PROJECT_ROOT, 'results')
HANDWRITTEN_DIR     = os.path.join(PROJECT_ROOT, 'handwritten_digits')

# Add src/ to path so we can import MyNetwork from train_mnist
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
from train_mnist import MyNetwork


# Loads and preprocesses a handwritten digit image to match MNIST format
def preprocess_digit_image(image_path):
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print(f'  Error: Could not read image {image_path}')
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize to 28x28
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

    # MNIST digits are white on black background
    # If our image has a light background (black digits on white paper), invert it
    if np.mean(resized) > 127:
        resized = 255 - resized

    # Convert to float tensor [0, 1] and add batch + channel dimensions
    tensor = torch.FloatTensor(resized).unsqueeze(0).unsqueeze(0) / 255.0

    # Normalize with MNIST statistics (mean=0.1307, std=0.3081)
    tensor = transforms.Normalize((0.1307,), (0.3081,))(tensor)

    return tensor, resized


# Runs all handwritten digit images through the network and displays results
def test_handwritten_digits(model, device, image_dir):
    # Collect all image files sorted by filename
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = sorted([f for f in os.listdir(image_dir)
                          if f.lower().endswith(valid_extensions)])

    if len(image_files) == 0:
        print(f'No images found in {image_dir}')
        print('Please add handwritten digit images (0.png, 1.png, ..., 9.png)')
        return

    print(f'Found {len(image_files)} images in {image_dir}\n')

    images = []
    predictions = []
    filenames = []

    print(f'{"File":<20} {"Pred":<6} {"Output Values"}')
    print('-' * 90)

    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        result = preprocess_digit_image(img_path)

        if result is None:
            continue

        tensor, processed_img = result
        images.append(processed_img)
        filenames.append(img_file)

        # Run through network
        with torch.no_grad():
            output = model(tensor.to(device))
            pred = output.argmax(dim=1).item()
            values = output[0].cpu().numpy()

        predictions.append(pred)
        values_str = ' '.join([f'{v:6.2f}' for v in values])
        print(f'{img_file:<20} {pred:<6} [{values_str}]')

    # Plot results
    if len(images) > 0:
        save_path = os.path.join(RESULTS_DIR, 'handwritten_results.png')
        plot_handwritten_results(images, predictions, filenames, save_path)


# Plots handwritten digits with their predictions in a grid
def plot_handwritten_results(images, predictions, filenames, save_path):
    n = len(images)
    cols = min(5, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))

    # Handle single row/col case for consistent indexing
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    for i in range(rows * cols):
        row, col = i // cols, i % cols
        if i < n:
            axes[row][col].imshow(images[i], cmap='gray')
            axes[row][col].set_title(f'Pred: {predictions[i]}\n({filenames[i]})',
                                      fontsize=9)
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])

    plt.suptitle('Handwritten Digit Recognition Results', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'\nSaved results to {save_path}')


# Main function: loads model and tests on handwritten digit images
def main(argv):

    # === Step 1: Setup device ===

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # === Step 2: Load trained model ===

    model_path = os.path.join(MODELS_DIR, 'mnist_cnn.pth')
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f'Loaded model from {model_path}\n')

    # === Step 3: Check for handwritten digit images ===

    if not os.path.exists(HANDWRITTEN_DIR):
        os.makedirs(HANDWRITTEN_DIR, exist_ok=True)
        print(f'Created directory: {HANDWRITTEN_DIR}')
        print('Please add your handwritten digit images (0.png, 1.png, ..., 9.png)')
        print('Use thick marker on white paper, crop each digit to a square image.')
        return

    # === Step 4: Test handwritten digits ===

    test_handwritten_digits(model, device, HANDWRITTEN_DIR)

    return


if __name__ == "__main__":
    main(sys.argv)