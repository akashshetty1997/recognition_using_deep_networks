# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: transfer_greek.py
#
# Purpose:
# Task 3: Re-use the pre-trained MNIST digit recognition network to recognize
# three Greek letters: alpha, beta, and gamma. Uses transfer learning by freezing
# existing weights and replacing the last layer with 3 output nodes.
#
# Usage:
#   python src/transfer_greek.py
#
# What it does:
#   1. Loads the pre-trained MNIST CNN model
#   2. Freezes all existing network weights
#   3. Replaces the last FC layer (fc2) with a new Linear(50, 3) layer
#   4. Creates DataLoader using ImageFolder with GreekTransform
#   5. Trains the modified network until near-perfect accuracy
#   6. Plots the training error curve
#   7. Saves the Greek letter model
#
# Greek letter images:
#   Place 133x133 color images in:
#     greek_letters/alpha/
#     greek_letters/beta/
#     greek_letters/gamma/

# import statements
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt

# Project root directory (one level up from src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory paths resolved from project root
MODELS_DIR      = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR     = os.path.join(PROJECT_ROOT, 'results')
GREEK_DIR       = os.path.join(PROJECT_ROOT, 'greek_letters')

# Add src/ to path so we can import MyNetwork from train_mnist
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
from train_mnist import MyNetwork


# Custom transform to convert Greek letter images to match MNIST format
class GreekTransform:
    """
    Converts RGB Greek letter images (133x133) to grayscale,
    scales down, center crops to 28x28, and inverts intensities
    to match MNIST format (white digits on black background).
    """

    def __init__(self):
        pass

    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36 / 128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)


# Trains the modified network on Greek letters for one epoch
def train_greek(model, device, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # Zero gradients, forward pass, compute loss, backprop, update weights
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        total_loss += loss.item() * len(data)
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(data)

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    print(f'  Epoch {epoch:3d}: Loss = {avg_loss:.4f}, Accuracy = {correct}/{total} ({accuracy:.1f}%)')
    return avg_loss, accuracy


# Plots training loss and accuracy curves for Greek letter training
def plot_greek_training(train_losses, train_accs, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    epochs = range(1, len(train_losses) + 1)

    # Loss plot
    ax1.plot(epochs, train_losses, 'b-o', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Greek Letters Training Loss')
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(epochs, train_accs, 'r-o', markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Greek Letters Training Accuracy')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved training curves to {save_path}')


# Main function: loads pre-trained MNIST model, modifies for Greek letters, trains
def main(argv):

    # === Step 1: Setup device ===

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}\n')

    # === Step 2: Load pre-trained MNIST network ===

    model = MyNetwork().to(device)
    model_path = os.path.join(MODELS_DIR, 'mnist_cnn.pth')
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    print(f'Loaded pre-trained MNIST model from {model_path}\n')

    # === Step 3: Freeze all network weights ===

    # Freezes the parameters for the whole network
    for param in model.parameters():
        param.requires_grad = False

    print('Froze all network weights')

    # === Step 4: Replace last layer with new Linear(50, 3) for 3 Greek letters ===

    model.fc2 = nn.Linear(50, 3)
    model = model.to(device)

    print('Replaced fc2 with Linear(50, 3) for alpha/beta/gamma\n')

    print('========================================')
    print('Modified Network:')
    print('========================================')
    print(model)
    print()

    # === Step 5: Create DataLoader for Greek letter images ===

    # Check that greek_letters directory exists with subfolders
    if not os.path.exists(GREEK_DIR):
        print(f'Error: Greek letters directory not found: {GREEK_DIR}')
        print('Please create greek_letters/alpha/, greek_letters/beta/, greek_letters/gamma/')
        return

    greek_train = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(
            GREEK_DIR,
            transform=torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                GreekTransform(),
                torchvision.transforms.Normalize((0.1307,), (0.3081,))
            ])
        ),
        batch_size=5,
        shuffle=True
    )

    # Print class mapping
    dataset = greek_train.dataset
    print(f'Classes: {dataset.classes}')
    print(f'Class to index: {dataset.class_to_idx}')
    print(f'Total training examples: {len(dataset)}\n')

    if len(dataset) == 0:
        print('Error: No images found in Greek letters directory')
        print('Please add images to greek_letters/alpha/, beta/, gamma/')
        return

    # === Step 6: Train the modified network ===

    # Only optimize parameters that require gradients (the new fc2 layer)
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=0.01, momentum=0.5)

    n_epochs = 100  # May need many epochs for only 27 examples
    train_losses = []
    train_accs = []

    print('========================================')
    print(f'Training for up to {n_epochs} epochs (early stop at 100% accuracy)')
    print('========================================')

    for epoch in range(1, n_epochs + 1):
        loss, acc = train_greek(model, device, greek_train, optimizer, epoch)
        train_losses.append(loss)
        train_accs.append(acc)

        # Stop early if perfect accuracy is reached
        if acc >= 100.0:
            print(f'\n  Perfect accuracy reached at epoch {epoch}!')
            break

    # === Step 7: Plot training curves ===

    print('\nPlotting training curves...')
    save_path = os.path.join(RESULTS_DIR, 'greek_training_curves.png')
    plot_greek_training(train_losses, train_accs, save_path)

    # === Step 8: Save the Greek letter model ===

    greek_model_path = os.path.join(MODELS_DIR, 'greek_model.pth')
    torch.save(model.state_dict(), greek_model_path)

    print(f'\n========================================')
    print(f'Transfer learning complete!')
    print(f'Final accuracy: {train_accs[-1]:.1f}%')
    print(f'Total epochs: {len(train_losses)}')
    print(f'Model saved to: {greek_model_path}')
    print(f'========================================')

    return


if __name__ == "__main__":
    main(sys.argv)