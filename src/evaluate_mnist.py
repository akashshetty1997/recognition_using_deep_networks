# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: evaluate_mnist.py
#
# Purpose:
# Task 1e: Read the trained network from file and run it on the first 10 examples
# in the test set. Print the 10 output values (2 decimal places), the predicted
# label, and the correct label for each. Also plot the first 9 digits as a 3x3
# grid with predictions above each image.
#
# Usage:
#   python src/evaluate_mnist.py
#
# What it does:
#   1. Loads the trained CNN model from models/mnist_cnn.pth
#   2. Sets the network to evaluation mode (disables dropout)
#   3. Runs the first 10 test examples through the network
#   4. Prints the 10 output values, predicted index, and correct label
#   5. Plots the first 9 test digits in a 3x3 grid with predictions

# import statements
import sys
import os
import torch
import torchvision
import matplotlib.pyplot as plt

# Project root directory (one level up from src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory paths resolved from project root
DATA_DIR    = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR  = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Add src/ to path so we can import MyNetwork from train_mnist
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
from train_mnist import MyNetwork


# Loads a trained model from file and sets it to evaluation mode
def load_model(model_path, device):
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    # Set to evaluation mode: dropout multiplies by (1 - dropout_rate) instead of zeroing
    model.eval()
    return model


# Runs the first 10 test examples through the network and prints results
def evaluate_first_ten(model, device, test_loader):
    # Get the first batch of test data
    examples = enumerate(test_loader)
    batch_idx, (data, targets) = next(examples)

    # Run first 10 examples through the network (no gradient computation needed)
    with torch.no_grad():
        output = model(data[:10].to(device))

    # === Print table of output values, predictions, and labels ===

    print(f'\n{"Idx":<5} {"Network Output Values (log probabilities)":<75} {"Pred":<6} {"Label":<6} {"Match"}')
    print('-' * 100)

    for i in range(10):
        values = output[i].cpu().numpy()
        pred = output[i].argmax().item()
        label = targets[i].item()
        correct = '✓' if pred == label else '✗'

        # Format each output value to 2 decimal places
        values_str = ' '.join([f'{v:6.2f}' for v in values])
        print(f'{i:<5} [{values_str}]  {pred:<6} {label:<6} {correct}')

    print()

    # Return data needed for plotting
    return data[:9], targets[:9], output[:9]


# Plots the first 9 test digits in a 3x3 grid with predictions above each
def plot_predictions(data, targets, output, save_path):
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))

    for i in range(9):
        row, col = i // 3, i % 3
        pred = output[i].argmax().item()
        label = targets[i].item()

        axes[row][col].imshow(data[i][0], cmap='gray')
        axes[row][col].set_title(f'Pred: {pred} (Label: {label})', fontsize=10)
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])

    plt.suptitle('First 9 MNIST Test Digits with Predictions', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved predictions plot to {save_path}')


# Main function: loads trained model, evaluates first 10 test examples, plots results
def main(argv):

    # === Step 1: Setup device ===

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # === Step 2: Load MNIST test data (not shuffled for consistent ordering) ===

    test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(DATA_DIR, train=False, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=1000, shuffle=False)

    # === Step 3: Load trained model ===

    model_path = os.path.join(MODELS_DIR, 'mnist_cnn.pth')
    model = load_model(model_path, device)
    print(f'Loaded model from {model_path}')
    print(f'Model set to evaluation mode')

    # === Step 4: Evaluate first 10 examples and print results ===

    data, targets, output = evaluate_first_ten(model, device, test_loader)

    # === Step 5: Plot first 9 predictions as 3x3 grid ===

    save_path = os.path.join(RESULTS_DIR, 'predictions_3x3.png')
    plot_predictions(data, targets, output, save_path)

    return


if __name__ == "__main__":
    main(sys.argv)