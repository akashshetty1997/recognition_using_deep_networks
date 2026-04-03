# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: train_transformer.py
#
# Purpose:
# Task 4: Re-implement the MNIST recognition network using transformer layers.
# Uses the provided NetTransformer template from Professor Maxwell and Andy Zhao.
# The forward method has been completed as required by the assignment.
#
# Usage:
#   python src/train_transformer.py
#
# What it does:
#   1. Splits 28x28 image into overlapping patches using nn.Unfold
#   2. Projects patches into token embeddings via linear layer
#   3. Adds learnable positional encodings
#   4. Passes tokens through a stack of transformer encoder layers
#   5. Pools tokens (mean or CLS) and classifies through MLP head
#   6. Trains on MNIST and plots training/testing curves
#
# Template credit: Bruce A. Maxwell and Andy Zhao, Spring 2026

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


# Configuration class for the transformer network
class NetConfig:

    def __init__(self,
                 name='vit_base',
                 dataset='mnist',
                 patch_size=4,
                 stride=2,
                 embed_dim=48,
                 depth=4,
                 num_heads=8,
                 mlp_dim=128,
                 dropout=0.1,
                 use_cls_token=False,
                 epochs=15,
                 batch_size=64,
                 lr=1e-3,
                 weight_decay=1e-4,
                 seed=0,
                 optimizer='adamw',
                 device='mps',
                 ):

        # Dataset fixed attributes
        self.image_size = 28
        self.in_channels = 1
        self.num_classes = 10

        # Variable things
        self.name = name
        self.dataset = dataset
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.use_cls_token = use_cls_token
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.optimizer = optimizer
        self.device = device

        # Config string for logging
        s = "Name,Dataset,PatchSize,Stride,Dim,Depth,Heads,MLPDim,Dropout,CLS,Epochs,Batch,LR,Decay,Seed,Optimizer,TestAcc,BestEpoch\n"
        s += "%s,%s,%d,%d,%d,%d,%d,%d,%0.2f,%s,%d,%d,%f,%f,%d,%s," % (
            self.name, self.dataset, self.patch_size, self.stride,
            self.embed_dim, self.depth, self.num_heads, self.mlp_dim,
            self.dropout, self.use_cls_token, self.epochs, self.batch_size,
            self.lr, self.weight_decay, self.seed, self.optimizer
        )
        self.config_string = s

        return


# Patch Embedding class: converts an image into a sequence of patch embeddings
class PatchEmbedding(nn.Module):
    """
    Converts an image into a sequence of patch embeddings.
    Input:  x of shape (B, C, H, W)
    Output: tokens of shape (B, N, D)
    where B = batch size, N = number of patches, D = embedding dimension
    """

    def __init__(self, image_size, patch_size, stride, in_channels, embed_dim):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.stride = stride
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        # Unfold extracts patches: supports overlapping (stride < patch_size)
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=stride)

        # Each patch is flattened into one vector
        self.patch_dim = in_channels * patch_size * patch_size

        # Project flattened patch into embedding space
        self.proj = nn.Linear(self.patch_dim, self.embed_dim)

        # Precompute number of patches
        self.num_patches = self._compute_num_patches()

    # Computes how many patches are extracted from the image
    def _compute_num_patches(self):
        positions_per_dim = ((self.image_size - self.patch_size) // self.stride) + 1
        return positions_per_dim * positions_per_dim

    # Extract patches and convert them to embeddings
    def forward(self, x):
        # Step 1: extract patches -> (B, patch_dim, N)
        x = self.unfold(x)
        # Step 2: transpose -> (B, N, patch_dim)
        x = x.transpose(1, 2)
        # Step 3: project into embedding space -> (B, N, embed_dim)
        x = self.proj(x)
        return x


# The Transformer Network class (template from Professor Maxwell and Andy Zhao)
class NetTransformer(nn.Module):
    """
    Vision Transformer for MNIST classification.
    Network structure:
        Patch embedding layer -> dropout ->
        Transformer encoder (depth layers with dropout) ->
        Token averaging or CLS token ->
        LayerNorm -> Linear + GELU + Linear -> log_softmax
    """

    # Defines the layers of the network
    def __init__(self, config):
        super(NetTransformer, self).__init__()

        # Make the patch embedding layer
        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            stride=config.stride,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        )

        # How many tokens are there?
        num_tokens = self.patch_embed.num_patches
        print("Number of tokens: %d" % (num_tokens))

        # Does it use a classifier token or a global average token?
        self.use_cls_token = config.use_cls_token

        # If using CLS token, create a learnable token parameter
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            total_tokens = num_tokens + 1
        else:
            self.cls_token = None
            total_tokens = num_tokens

        # Learnable positional embedding, one for each token
        self.pos_embed = nn.Parameter(
            torch.zeros(1, total_tokens, config.embed_dim))
        self.pos_dropout = nn.Dropout(config.dropout)

        # Transformer encoder layer with multi-head attention, FFN, norm, residual
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_dim,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )

        # Stack of transformer layers
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.depth,
        )

        # Final normalization layer prior to classification
        self.norm = nn.LayerNorm(config.embed_dim)

        # Classification MLP head
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.mlp_dim),
            nn.GELU(),
            nn.Linear(config.mlp_dim, config.num_classes)
        )

        return

    # Initialize special parameters (positional embedding, CLS token)
    def _init_parameters(self):
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    # Computes a forward pass through the transformer
    # Input x: (B, 1, 28, 28) -> Output: logits (B, num_classes)
    def forward(self, x):
        # Execute the patch embedding layer
        x = self.patch_embed(x)

        # Get the batch size (0 dimension of x)
        batch_size = x.size(0)

        # Add the optional CLS token to the set
        if self.use_cls_token:
            cls_token = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # Add the learnable positional embedding to each token
        x = x + self.pos_embed

        # Run the dropout layer right after the patch embedding
        x = self.pos_dropout(x)

        # Run the transformer encoder
        x = self.encoder(x)

        # Either pool the tokens or use the CLS token (first token)
        if self.use_cls_token:
            x = x[:, 0]  # Classify based on the CLS token
        else:
            x = x.mean(dim=1)  # Classify using the mean token vector

        # Final normalization of the token to classify
        x = self.norm(x)

        # Call the classification MLP
        x = self.classifier(x)

        # Return the softmax of the output layer
        return F.log_softmax(x, dim=1)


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

    # === Step 1: Setup configuration with default settings ===

    config = NetConfig(
        patch_size=4,
        stride=2,
        embed_dim=48,
        depth=4,
        num_heads=8,
        mlp_dim=128,
        dropout=0.1,
        use_cls_token=False,
        epochs=15,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        seed=0,
        optimizer='adamw',
        device='cpu',
    )

    torch.manual_seed(config.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Create output directories
    os.makedirs(DATA_DIR, exist_ok=True)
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
        batch_size=config.batch_size, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(DATA_DIR, train=False, download=True,
                                   transform=torchvision.transforms.Compose([
                                       torchvision.transforms.ToTensor(),
                                       torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                   ])),
        batch_size=1000, shuffle=False)

    print(f'Training set: {len(train_loader.dataset)} examples')
    print(f'Test set:     {len(test_loader.dataset)} examples')

    # === Step 3: Initialize transformer model ===

    model = NetTransformer(config).to(device)

    print(f'\nTransformer Network Architecture:')
    print(model)
    print()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')

    # Print config string
    print(f'\nConfig: {config.config_string}\n')

    # Use AdamW optimizer (as specified in config)
    optimizer = optim.AdamW(model.parameters(), lr=config.lr,
                            weight_decay=config.weight_decay)

    # === Step 4: Train the model epoch by epoch ===

    print('========================================')
    print(f'Training for {config.epochs} epochs')
    print(f'Batch size: {config.batch_size}, LR: {config.lr}, Optimizer: AdamW')
    print(f'Patch size: {config.patch_size}, Stride: {config.stride}')
    print(f'Embed dim: {config.embed_dim}, Depth: {config.depth}, Heads: {config.num_heads}')
    print('========================================\n')

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(1, config.epochs + 1):
        print(f'--- Epoch {epoch}/{config.epochs} ---')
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
    print(f'Best test accuracy:      {max(test_accs):.2f}% (epoch {test_accs.index(max(test_accs)) + 1})')
    print(f'Model saved to: {model_path}')
    print(f'========================================')

    return


if __name__ == "__main__":
    main(sys.argv)