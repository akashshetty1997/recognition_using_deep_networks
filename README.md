# Recognition Using Deep Networks
## CS 5330 - Pattern Recognition & Computer Vision | Project 5

**Author:** Akash Shridhar Shetty, Skandhan Madhusudhana  
**Date:** April 2026  

## Project Overview
This project explores building, training, analyzing, and modifying deep networks for recognition tasks using the MNIST digit dataset and PyTorch.

## Tasks
1. **Task 1** – Build and train a CNN for MNIST digit recognition (`train_mnist.py`)
2. **Task 2** – Load trained network and evaluate on test set (`evaluate_mnist.py`)
3. **Task 3** – Test network on custom handwritten digit images (`test_handwritten.py`)
4. **Task 4** – Examine and analyze network filters (`examine_network.py`)
5. **Task 5** – Transfer learning on Greek letters (α, β, γ) (`transfer_greek.py`)
6. **Task 6** – Re-implement network using transformer layers (`train_transformer.py`)
7. **Task 7** – Design your own experiment (`experiment.py`)

## Directory Structure
```
recognition_using_deep_networks/
├── src/                    # Source code
│   └── train_mnist.py      # Task 1: Build & train CNN
├── data/                   # MNIST data (auto-downloaded)
├── models/                 # Saved model files (.pth)
├── results/                # Plots, figures, outputs
├── greek_letters/          # Greek letter training images
│   ├── alpha/
│   ├── beta/
│   └── gamma/
├── handwritten_digits/     # Custom handwritten digit images
├── report/                 # Report files
├── requirements.txt        # Python dependencies
└── README.md
```

## Environment Setup

```bash
# 1. Create virtual environment
python3 -m venv venv

# 2. Activate virtual environment
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Run
All scripts use absolute paths based on their location, so they can be run from **anywhere**.

```bash
# Task 1: Train the network
python src/train_mnist.py
```

## Time Travel Days
N/A

## Links
- Greek letter examples: [link]
- Handwritten digit images: [link]

## Acknowledgements
- PyTorch tutorials and documentation
- CS 5330 course materials by Professor Maxwell
- AI assistance from Claude (Anthropic) for code guidance and debugging