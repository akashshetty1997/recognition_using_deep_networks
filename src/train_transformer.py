# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: train_transformer.py
#
# Purpose:
# Task 4: Re-implement the MNIST recognition network using transformer layers
# instead of convolutional layers. Divides the 28x28 image into patches,
# embeds them as tokens, passes through a transformer encoder, and classifies.
#
# Usage:
#   python src/train_transformer.py
#
# What it does:
#   1. Divides 28x28 image into patches (7x7 patches = 16 tokens)
#   2. Projects each patch through a linear layer to create token embeddings
#   3. Adds a CLS token and positional encodings
#   4. Passes tokens through a transformer encoder
#   5. Uses CLS token output for classification through FC layers
#   6. Trains on MNIST and plots training/testing curves
#
# Transformer Architecture:
#   patch_embed:  patch_size*patch_size -> embed_dim (linear projection)
#   cls_token:    learnable classification token
#   pos_embed:    learnable positional encoding
#   encoder:      num_layers transformer encoder layers with num_heads attention
#   fc1:          embed_dim -> 50 + ReLU + Dropout
#   fc2:          50 -> 10 + log_softmax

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
DATA_DIR    = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR  = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')


# Transformer-based network for MNIST digit recognition
class NetTransformer(nn.Module):
    """
    Vision Transformer for MNIST classification.
    Divides 28x28 image into patches, embeds them as tokens,
    passes through transformer encoder, and classifies using CLS token.
    """

    def __init__(self, patch_size=7, embed_dim=64, num_heads=4,
                 num_layers=2, num_classes=10, dropout=0.1):
        super(NetTransformer, self).__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        # Number of patches: (28 / 7)^2 = 16 for patch_size=7
        self.num_patches = (28 // patch_size) ** 2

        # Step 1: Patch embedding - linear projection of flattened patches
        # Each patch is patch_size * patch_size pixels -> embed_dim dimensions
        self.patch_embed = nn.Linear(patch_size * patch_size, embed_dim)

        # CLS token: a learnable token prepended to the sequence for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Positional encoding: learnable position embeddings for each token + CLS
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))

        # Dropout after embedding
        self.embed_dropout = nn.Dropout(dropout)

        # Step 2: Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Step 3 & 4: Classification head
        # Linear layer + ReLU + Dropout -> final output layer
        self.fc1 = nn.Linear(embed_dim, 50)
        self.fc_dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(50, num_classes)

    # Computes a forward pass: image -> patches -> embed -> transformer -> classify
    def forward(self, x):
        batch_size = x.shape[0]

        # === Step 1: Create patches from the image ===
        # Input: [B, 1, 28, 28] -> unfold into patches -> [B, num_patches, patch_size^2]
        patches = x.unfold(2, self.patch_size, self.patch_size) \
                   .unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(batch_size, -1,
                                            self.patch_size * self.patch_size)

        # === Step 2: Embed patches through linear layer ===
        # [B, num_patches, patch_size^2] -> [B, num_patches, embed_dim]
        tokens = self.patch_embed(patches)

        # === Step 3: Prepend CLS token ===
        # [B, 1, embed_dim] -> cat -> [B, num_patches+1, embed_dim]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        # === Step 4: Add positional encoding and apply dropout ===
        tokens = tokens + self.pos_embed
        tokens = self.embed_dropout(tokens)

        # === Step 5: Pass through transformer encoder ===
        tokens = self.transformer_encoder(tokens)

        # === Step 6: Use CLS token output for classification ===
        cls_output = tokens[:, 0]  # First token is the CLS token

        # === Step 7: Classification head ===
        x = F.relu(self.fc1(cls_output))
        x = self.fc_dropout(x)
        x = F.log_softmax(self.fc2(x), dim=1)

        return x


# Trains the transformer network for one epoch, returns average loss and accuracy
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


# Evaluates the transformer network on the test set, returns loss and accuracy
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


# Plots training/testing loss and accuracy curves for the transformer
def plot_training_curves(train_losses, test_losses, train_accs, test_accs, save_path):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss plot
    ax1.plot(epochs, train_losses, 'b-o', markersize=4, label='Training Loss')
    ax1.plot(epochs, test_losses, 'r-o', markersize=4, label='Testing Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Transformer: Training and Testing Error')
    ax1.legend()
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(epochs, train_accs, 'b-o', markersize=4, label='Training Accuracy')
    ax2.plot(epochs, test_accs, 'r-o', markersize=4, label='Testing Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Transformer: Training and Testing Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved training curves to {save_path}')


# Main function: builds, trains, and evaluates the transformer model on MNIST
def main(argv):

    # === Step 1: Set hyperparameters ===

    n_epochs = 10
    batch_size_train = 64
    batch_size_test = 1000
    learning_rate = 0.001
    random_seed = 42

    torch.manual_seed(random_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Create output directories if they don't exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # === Step 2: Load MNIST dataset ===

    print('\nLoading MNIST dataset...')

    train_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(DATA_DIR, train=True, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=batch_size_train, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(DATA_DIR, train=False, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=batch_size_test, shuffle=False)

    print(f'Training set: {len(train_loader.dataset)} examples')
    print(f'Test set:     {len(test_loader.dataset)} examples')

    # === Step 3: Initialize transformer model ===

    model = NetTransformer(
        patch_size=7,       # 7x7 patches -> 16 patches from 28x28 image
        embed_dim=64,       # Token embedding dimension
        num_heads=4,        # Number of attention heads
        num_layers=2,       # Number of transformer encoder layers
        num_classes=10,     # 10 digit classes
        dropout=0.1         # Dropout rate
    ).to(device)

    print(f'\nTransformer Network Architecture:')
    print(model)
    print()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}\n')

    # Use Adam optimizer (works better with transformers than SGD)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # === Step 4: Train the model epoch by epoch ===

    print('========================================')
    print(f'Training for {n_epochs} epochs')
    print(f'Batch size: {batch_size_train}, LR: {learning_rate}, Optimizer: Adam')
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

    # === Step 5: Plot training curves ===

    print('Plotting training curves...')
    plot_training_curves(train_losses, test_losses, train_accs, test_accs,
                         save_path=os.path.join(RESULTS_DIR, 'transformer_training_curves.png'))

    # === Step 6: Save the model ===

    model_path = os.path.join(MODELS_DIR, 'mnist_transformer.pth')
    torch.save(model.state_dict(), model_path)

    print(f'\n========================================')
    print(f'Transformer training complete!')
    print(f'Final training accuracy: {train_accs[-1]:.2f}%')
    print(f'Final test accuracy:     {test_accs[-1]:.2f}%')
    print(f'Model saved to: {model_path}')
    print(f'========================================')

    return


if __name__ == "__main__":
    main(sys.argv)