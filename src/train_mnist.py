# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: train_mnist.py
#
# Purpose:
# Task 1: Build and train a CNN to recognize digits using the MNIST database,
# then save the trained network to a file for reuse in later tasks.
#
# Usage:
#   python src/train_mnist.py
#
# What it does:
#   1. Downloads and loads the MNIST digit dataset (60k train, 10k test)
#   2. Plots the first six example digits from the test set
#   3. Builds a CNN with two conv layers, dropout, and two FC layers
#   4. Trains the model for 5 epochs, evaluating after each epoch
#   5. Plots training/testing error and accuracy curves
#   6. Saves the trained model to models/mnist_cnn.pth
#
# Network Architecture:
#   conv1:      1 -> 10 filters, 5x5 kernel
#   maxpool:    2x2 window + ReLU
#   conv2:      10 -> 20 filters, 5x5 kernel
#   dropout:    p=0.5
#   maxpool:    2x2 window + ReLU
#   flatten:    20 * 4 * 4 = 320
#   fc1:        320 -> 50 + ReLU
#   fc2:        50 -> 10 + log_softmax

# import statements
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import matplotlib.pyplot as plt


# CNN Network class for MNIST digit recognition
class MyNetwork(nn.Module):
    """
    CNN with two convolutional layers, dropout, and two fully connected layers.
    Input:  1x28x28 grayscale image
    Output: 10-class log probability vector
    """

    def __init__(self):
        super(MyNetwork, self).__init__()
        # Convolution layer 1: 1 input channel, 10 filters, 5x5 kernel
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        # Convolution layer 2: 10 input channels, 20 filters, 5x5 kernel
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        # Dropout layer with 50% dropout rate
        self.conv2_drop = nn.Dropout2d(p=0.5)
        # Fully connected layer 1: 320 inputs (20 * 4 * 4) -> 50 nodes
        self.fc1 = nn.Linear(320, 50)
        # Fully connected layer 2: 50 -> 10 output classes
        self.fc2 = nn.Linear(50, 10)

    # Computes a forward pass through the network
    def forward(self, x):
        # Conv1 -> MaxPool 2x2 -> ReLU
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        # Conv2 -> Dropout -> MaxPool 2x2 -> ReLU
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        # Flatten the tensor: 20 channels * 4 * 4 = 320
        x = x.view(-1, 320)
        # FC1 -> ReLU
        x = F.relu(self.fc1(x))
        # FC2 -> log_softmax for NLL loss
        x = F.log_softmax(self.fc2(x), dim=1)
        return x


# Trains the network for one epoch, returns average loss and accuracy
def train_network(model, device, train_loader, optimizer, epoch, log_interval=100):
    model.train()
    train_loss = 0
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
        train_loss += F.nll_loss(output, target, reduction='sum').item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(data)

        # Print progress at intervals
        if batch_idx % log_interval == 0:
            print(f'  Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

    avg_loss = train_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# Evaluates the network on a dataset, returns average loss and accuracy
def test_network(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f'  Test set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return test_loss, accuracy


# Plots the first six example digits from the test set as a 2x3 grid
def plot_first_six(test_loader, save_path='results/first_six_digits.png'):
    examples = enumerate(test_loader)
    batch_idx, (data, targets) = next(examples)

    fig, axes = plt.subplots(2, 3, figsize=(8, 6))
    for i in range(6):
        row, col = i // 3, i % 3
        axes[row][col].imshow(data[i][0], cmap='gray')
        axes[row][col].set_title(f'Label: {targets[i].item()}')
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])

    plt.suptitle('First Six MNIST Test Digits')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved plot to {save_path}')


# Plots training/testing loss and accuracy curves side by side
def plot_training_curves(train_losses, test_losses, train_accs, test_accs,
                         save_path='results/training_curves.png'):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss plot
    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss')
    ax1.plot(epochs, test_losses, 'r-o', label='Testing Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Negative Log Likelihood Loss')
    ax1.set_title('Training and Testing Error')
    ax1.legend()
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(epochs, train_accs, 'b-o', label='Training Accuracy')
    ax2.plot(epochs, test_accs, 'r-o', label='Testing Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Testing Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved training curves to {save_path}')


# Main function: loads MNIST data, builds CNN, trains, and saves model
def main(argv):

    # === Step 1: Set hyperparameters ===

    n_epochs = 5
    batch_size_train = 64
    batch_size_test = 1000
    learning_rate = 0.01
    momentum = 0.5
    random_seed = 42

    torch.manual_seed(random_seed)

    # Use GPU if available, otherwise CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # === Step 2: Load MNIST dataset ===

    print('\nLoading MNIST dataset...')

    # Training data with normalization (mean=0.1307, std=0.3081 are MNIST statistics)
    train_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST('data', train=True, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=batch_size_train, shuffle=True)

    # Test data (not shuffled so we always get the same order)
    test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST('data', train=False, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=batch_size_test, shuffle=False)

    print(f'Training set: {len(train_loader.dataset)} examples')
    print(f'Test set:     {len(test_loader.dataset)} examples')

    # === Step 3: Plot first six test digits ===

    print('\nPlotting first six test digits...')
    plot_first_six(test_loader, save_path='results/first_six_digits.png')

    # === Step 4: Initialize network and optimizer ===

    model = MyNetwork().to(device)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    print(f'\nNetwork Architecture:')
    print(model)
    print()

    # === Step 5: Train the model epoch by epoch ===

    print('========================================')
    print(f'Training for {n_epochs} epochs')
    print(f'Batch size: {batch_size_train}, LR: {learning_rate}, Momentum: {momentum}')
    print('========================================\n')

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(1, n_epochs + 1):
        print(f'--- Epoch {epoch}/{n_epochs} ---')
        train_loss, train_acc = train_network(model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test_network(model, device, test_loader)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

    # === Step 6: Plot training curves ===

    print('Plotting training curves...')
    plot_training_curves(train_losses, test_losses, train_accs, test_accs,
                         save_path='results/training_curves.png')

    # === Step 7: Save the trained model ===

    model_path = 'models/mnist_cnn.pth'
    torch.save(model.state_dict(), model_path)

    print('\n========================================')
    print('Training complete!')
    print(f'Final training accuracy: {train_accs[-1]:.2f}%')
    print(f'Final test accuracy:     {test_accs[-1]:.2f}%')
    print(f'Model saved to: {model_path}')
    print('========================================')

    return


if __name__ == "__main__":
    main(sys.argv)