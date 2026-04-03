# Name: Akash Shridhar Shetty, Skandhan Madhusudhana
# Date: April 2026
# File: experiment.py
#
# Purpose:
# Task 5: Design your own experiment. Evaluate the effect of changing different
# aspects of the CNN network on Fashion MNIST. Uses a linear search strategy:
# hold two parameters constant, optimize the third, then carry the best value
# forward in a round-robin fashion.
#
# Usage:
#   python src/experiment.py
#
# What it does:
#   1. Loads Fashion MNIST dataset (more challenging than digits)
#   2. Defines a configurable CNN where architecture dimensions can be varied
#   3. Explores 3 dimensions:
#      - Dimension 1: Dropout rate (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
#      - Dimension 2: Number of conv1 filters (5, 10, 15, 20, 25, 30, 40)
#      - Dimension 3: FC hidden nodes (20, 30, 50, 75, 100, 150, 250)
#   4. Uses linear search: optimize one dimension at a time, carry best forward
#   5. Trains each config for 5 epochs, records train/test accuracy
#   6. Plots results for each dimension and saves a summary CSV
#
# Hypotheses (predictions before running):
#   H1 (Dropout rate): Moderate dropout (0.2-0.4) will outperform both no dropout
#       (overfitting) and high dropout (underfitting). Too much dropout will
#       significantly hurt training accuracy while providing no test benefit.
#   H2 (Conv1 filters): More filters will improve accuracy up to a point (~20-25),
#       then plateau or slightly decrease due to overfitting. Training time will
#       increase linearly with filter count.
#   H3 (FC hidden nodes): More hidden nodes will help up to ~100-150, then plateau.
#       Very few nodes (20-30) will bottleneck the network and reduce accuracy.
#       Diminishing returns beyond 150 nodes.
#
# Metrics:
#   - Test accuracy (primary metric for optimization)
#   - Training accuracy (to detect overfitting: large gap = overfitting)
#   - Training time per configuration

# import statements
import sys
import os
import time
import csv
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
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')


# Configurable CNN for experimentation
class ExperimentCNN(nn.Module):
    """
    Configurable CNN where architecture dimensions can be varied:
    - num_conv1_filters: number of filters in first conv layer
    - num_conv2_filters: number of filters in second conv layer
    - dropout_rate: dropout probability
    - fc_hidden_nodes: number of hidden nodes in the dense layer
    """

    def __init__(self, num_conv1_filters=10, num_conv2_filters=20,
                 dropout_rate=0.5, fc_hidden_nodes=50):
        super(ExperimentCNN, self).__init__()

        # Conv kernel size fixed at 5x5 for this experiment
        k = 5

        self.conv1 = nn.Conv2d(1, num_conv1_filters, kernel_size=k)
        self.conv2 = nn.Conv2d(num_conv1_filters, num_conv2_filters, kernel_size=k)
        self.conv2_drop = nn.Dropout2d(p=dropout_rate)

        # Calculate flattened size after convolutions and pooling
        # 28 -> conv1(k=5) -> 24 -> pool(2) -> 12 -> conv2(k=5) -> 8 -> pool(2) -> 4
        flat_size = num_conv2_filters * 4 * 4

        self.fc1 = nn.Linear(flat_size, fc_hidden_nodes)
        self.fc2 = nn.Linear(fc_hidden_nodes, 10)
        self.flat_size = flat_size

    # Forward pass through the configurable network
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, self.flat_size)
        x = F.relu(self.fc1(x))
        x = F.log_softmax(self.fc2(x), dim=1)
        return x


# Trains and evaluates a single configuration, returns train/test accuracy and time
def run_single_experiment(config, device, train_loader, test_loader, n_epochs=5):
    """
    Trains a network with the given config for n_epochs.
    Returns: (train_accuracy, test_accuracy, elapsed_time)
    """
    start_time = time.time()

    try:
        model = ExperimentCNN(
            num_conv1_filters=config['conv1_filters'],
            num_conv2_filters=config['conv2_filters'],
            dropout_rate=config['dropout_rate'],
            fc_hidden_nodes=config['fc_hidden_nodes']
        ).to(device)
    except Exception as e:
        print(f'    Error creating model: {e}')
        return None, None, 0

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    # Train for n_epochs
    for epoch in range(1, n_epochs + 1):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

    # === Evaluate training accuracy ===
    model.eval()
    train_correct = 0
    with torch.no_grad():
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            train_correct += pred.eq(target.view_as(pred)).sum().item()
    train_acc = 100. * train_correct / len(train_loader.dataset)

    # === Evaluate test accuracy ===
    test_correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            test_correct += pred.eq(target.view_as(pred)).sum().item()
    test_acc = 100. * test_correct / len(test_loader.dataset)

    elapsed = time.time() - start_time

    return train_acc, test_acc, elapsed


# Explores one dimension while holding others at their current best values
def explore_dimension(dim_name, dim_values, base_config, device,
                      train_loader, test_loader, n_epochs=5):
    """
    Varies one dimension across dim_values while keeping other params from base_config.
    Returns list of result dicts and the best value found.
    """
    results = []
    best_test_acc = 0
    best_value = dim_values[0]

    for value in dim_values:
        config = base_config.copy()
        config[dim_name] = value

        print(f'    {dim_name} = {value:<8}', end='', flush=True)

        train_acc, test_acc, elapsed = run_single_experiment(
            config, device, train_loader, test_loader, n_epochs
        )

        if test_acc is not None:
            result = {
                'dimension': dim_name,
                'value': value,
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'time_seconds': elapsed,
                **config
            }
            results.append(result)

            print(f'  Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  Time: {elapsed:.1f}s')

            # Track the best value for this dimension
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_value = value
        else:
            print(f'  FAILED')

    print(f'\n    >>> Best {dim_name} = {best_value} (test acc: {best_test_acc:.2f}%)\n')

    return results, best_value


# Plots results for a single dimension: train/test accuracy and time
def plot_dimension_results(dim_name, results, round_num, save_dir):
    values = [r['value'] for r in results]
    train_accs = [r['train_accuracy'] for r in results]
    test_accs = [r['test_accuracy'] for r in results]
    times = [r['time_seconds'] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy plot
    ax1.plot(values, train_accs, 'b-o', label='Training Accuracy')
    ax1.plot(values, test_accs, 'r-o', label='Testing Accuracy')
    ax1.set_xlabel(dim_name)
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title(f'Round {round_num}: Effect of {dim_name}')
    ax1.legend()
    ax1.grid(True)

    # Time plot
    ax2.plot(values, times, 'g-o')
    ax2.set_xlabel(dim_name)
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title(f'Round {round_num}: Training Time vs {dim_name}')
    ax2.grid(True)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'experiment_round{round_num}_{dim_name}.png')
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'    Saved plot to {save_path}')


# Plots a summary comparison of all dimensions
def plot_summary(all_results, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Group results by dimension
    dimensions = {}
    for r in all_results:
        dim = r['dimension']
        if dim not in dimensions:
            dimensions[dim] = []
        dimensions[dim].append(r)

    for idx, (dim_name, results) in enumerate(dimensions.items()):
        values = [r['value'] for r in results]
        test_accs = [r['test_accuracy'] for r in results]

        axes[idx].plot(values, test_accs, 'r-o', markersize=6)
        axes[idx].set_xlabel(dim_name)
        axes[idx].set_ylabel('Test Accuracy (%)')
        axes[idx].set_title(f'Test Accuracy vs {dim_name}')
        axes[idx].grid(True)

    plt.suptitle('Experiment Summary: Test Accuracy Across All Dimensions', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'experiment_summary.png')
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Saved summary plot to {save_path}')


# Saves all experiment results to a CSV file
def save_results_csv(results, filepath):
    if not results:
        return

    keys = results[0].keys()
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    print(f'Saved results to {filepath}')


# Main function: runs the full experiment suite on Fashion MNIST
def main(argv):

    # === Step 1: Setup ===

    random_seed = 42
    torch.manual_seed(random_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # === Step 2: Load Fashion MNIST dataset ===

    print('\nLoading Fashion MNIST dataset...')

    # Fashion MNIST class names for reference
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    train_loader = torch.utils.data.DataLoader(
        torchvision.datasets.FashionMNIST(DATA_DIR, train=True, download=True,
                                          transform=torchvision.transforms.Compose([
                                              torchvision.transforms.ToTensor(),
                                              torchvision.transforms.Normalize((0.2860,), (0.3530,))
                                          ])),
        batch_size=64, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.FashionMNIST(DATA_DIR, train=False, download=True,
                                          transform=torchvision.transforms.Compose([
                                              torchvision.transforms.ToTensor(),
                                              torchvision.transforms.Normalize((0.2860,), (0.3530,))
                                          ])),
        batch_size=1000, shuffle=False)

    print(f'Training set: {len(train_loader.dataset)} examples')
    print(f'Test set:     {len(test_loader.dataset)} examples')
    print(f'Classes:      {class_names}\n')

    # === Step 3: Define experiment plan ===

    # Three dimensions to explore
    dim_definitions = {
        'dropout_rate':   [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        'conv1_filters':  [5, 10, 15, 20, 25, 30, 40],
        'fc_hidden_nodes': [20, 30, 50, 75, 100, 150, 250],
    }

    # Baseline configuration (starting point)
    current_best = {
        'conv1_filters':  10,
        'conv2_filters':  20,    # Fixed: always 2x conv1_filters
        'dropout_rate':   0.5,
        'fc_hidden_nodes': 50,
    }

    n_epochs = 5
    total_configs = sum(len(v) for v in dim_definitions.values())

    print('========================================')
    print('Experiment Plan')
    print('========================================')
    print(f'Dataset:     Fashion MNIST')
    print(f'Epochs:      {n_epochs} per configuration')
    print(f'Strategy:    Linear search (optimize one dimension at a time)')
    print(f'Dimensions:  {list(dim_definitions.keys())}')
    print(f'Configs per round: {total_configs}')
    print(f'Rounds:      3 (round-robin)')
    print(f'Total configs: ~{total_configs * 3}')
    print()
    print('Hypotheses:')
    print('  H1 (dropout_rate): Moderate dropout (0.2-0.4) will outperform')
    print('      extremes. Too much dropout hurts training, too little overfits.')
    print('  H2 (conv1_filters): More filters improve accuracy up to ~20-25,')
    print('      then plateau. Training time scales linearly with filter count.')
    print('  H3 (fc_hidden_nodes): More nodes help up to ~100-150, then plateau.')
    print('      Very few nodes (20-30) bottleneck the network.')
    print('========================================\n')

    all_results = []
    start_total = time.time()

    # === Step 4: Execute experiment — 3 rounds of round-robin optimization ===

    dim_order = ['dropout_rate', 'conv1_filters', 'fc_hidden_nodes']

    for round_num in range(1, 4):
        print(f'============ ROUND {round_num}/3 ============')
        print(f'Current best config: {current_best}\n')

        for dim_name in dim_order:
            print(f'  --- Exploring {dim_name} ---')

            # Build base config from current best values
            base_config = current_best.copy()

            # When exploring conv1_filters, also update conv2_filters to 2x
            results, best_val = explore_dimension(
                dim_name, dim_definitions[dim_name],
                base_config, device, train_loader, test_loader, n_epochs
            )

            # Update current best with the winner
            current_best[dim_name] = best_val

            # If we changed conv1_filters, update conv2_filters to 2x
            if dim_name == 'conv1_filters':
                current_best['conv2_filters'] = best_val * 2

            all_results.extend(results)

            # Plot results for this dimension
            plot_dimension_results(dim_name, results, round_num,
                                   save_dir=RESULTS_DIR)

    total_time = time.time() - start_total

    # === Step 5: Save results and generate summary ===

    print('\n========================================')
    print('Experiment Complete!')
    print('========================================')
    print(f'Total configurations tested: {len(all_results)}')
    print(f'Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)')
    print(f'\nFinal optimized config:')
    print(f'  conv1_filters:  {current_best["conv1_filters"]}')
    print(f'  conv2_filters:  {current_best["conv2_filters"]}')
    print(f'  dropout_rate:   {current_best["dropout_rate"]}')
    print(f'  fc_hidden_nodes: {current_best["fc_hidden_nodes"]}')

    # Find overall best result
    if all_results:
        best = max(all_results, key=lambda r: r['test_accuracy'])
        print(f'\nBest test accuracy seen: {best["test_accuracy"]:.2f}%')
        print(f'  Config: dropout={best["dropout_rate"]}, '
              f'conv1={best["conv1_filters"]}, fc={best["fc_hidden_nodes"]}')

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, 'experiment_results.csv')
    save_results_csv(all_results, csv_path)

    # Plot summary
    print('\nGenerating summary plot...')
    plot_summary(all_results, RESULTS_DIR)

    print('\n========================================')
    print('All plots and results saved to results/')
    print('========================================')

    return


if __name__ == "__main__":
    main(sys.argv)