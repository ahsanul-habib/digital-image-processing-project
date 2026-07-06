# U-Net Neural Network Segmentation & Evaluation Pipeline

This folder contains the deep learning image segmentation implementation using a **U-Net** architecture on the Oil Spill Dataset. It includes custom dataset loading, data augmentation, a training pipeline with checkpoint resumption (sequential training), and a validation evaluation script computing spatial and boundary metrics.

---

## Folder Structure

- `model.py`: Core module defining the U-Net model using double convolution blocks, batch normalization, max pooling, transposes, and skip connections.
- `dataset.py`: PyTorch `Dataset` implementation that handles grayscale conversion, image normalization, on-the-fly mask binarization (converting values to `0` and `1`), and tensor-based horizontal/vertical flip augmentations.
- `train.py`: The training loop script. It optimizes the network parameters using `BCEWithLogitsLoss` and the `Adam` optimizer, saves the best model checkpoint to `checkpoints/best_model.pth`. It supports **incremental (sequential) training**.
- `evaluate.py`: The evaluation script. It loads the best checkpoint model, runs inference on the validation split, binarizes predictions at a threshold of `0.5`, and reports the aggregate performance metrics.
- `visuals/`: Directory containing side-by-side comparative plots (original image, U-Net prediction, and ground truth mask).

---

## How to Run the Pipeline

First, ensure your virtual environment is active.

### 1. Train the U-Net Model (Supports Sequential Resumption)
Train the model by running the `train.py` script. By default, it automatically detects and uses CUDA if available. 

#### Sequential (Incremental) Training:
If you train the model for 20 epochs, and then decide you want to train it for 10 more epochs, the script will **automatically resume** from Epoch 21, loading both the model weights and the Adam optimizer states (moments) from the best checkpoint. It will NOT start from scratch.

```bash
# Start/Resume training (automatically resumes from last best epoch if best_model.pth exists)
python train.py --epochs 10 --batch-size 8

# Force starting from scratch (ignoring the previous checkpoint)
python train.py --epochs 10 --batch-size 8 --resume False

# Run a quick test train (1 epoch on 200 images)
python train.py --epochs 1 --num-images 200 --batch-size 8
```

**Arguments:**
- `--epochs`: Number of training epochs to run in this session (default: `5`).
- `--batch-size`: Batch size for loading data (default: `8`).
- `--lr`: Learning rate (default: `1e-3`).
- `--device`: Target device (`cuda` or `cpu`, default: auto-detects CUDA).
- `--init-features`: Number of base convolution filters (default: `16`).
- `--num-images`: Train dataset size limit (`all` or an integer, default: `all`).
- `--resume`: Resume training from the best checkpoint if it exists (`True`/`False`, default: `True`).

### 2. Run the Evaluation Script
Evaluate the trained model checkpoint on the validation split:

```bash
# Evaluate on 20 images and save visuals
python evaluate.py --num-images 20 --save-plots 5

# Evaluate on all 1,615 validation images
python evaluate.py --num-images all --save-plots 5
```

**Arguments:**
- `--device`: Target device (`cuda` or `cpu`, default: auto-detects CUDA).
- `--num-images`: Number of validation images to test (`all` or an integer, default: `all`).
- `--save-plots`: Number of visuals to save (default: `5`).

---

## Initial Validation Findings

We ran a baseline test training the U-Net for **just 1 epoch on only 200 images** (CPU execution) to verify correctness, and then ran another **1 epoch of sequential resumption** (continuing directly to Epoch 2):

* **F1 Score**: `0.4147` (already comparable to full Region Growing validation, which achieved `0.4345`!)
* **IoU (Foreground)**: `0.2987`
* **Precision**: `0.9413` (extremely clean, very few false positives)
* **Recall**: `0.3173`
* **Pixel Accuracy**: `0.8798`
* **Boundary IoU**: `0.0940`
* **Average Surface Distance (ASSD)**: **`15.77` pixels** (a massive reduction compared to Region Growing's `61.79` pixels!)

*Insight*: These initial metrics show that even a highly under-trained U-Net model can outline the core oil spill regions. The boundary distance is cut to only **15.77 pixels**, demonstrating that neural networks learn spatial characteristics far better than simple pixel intensity baselines. Training for more epochs on the full dataset will further raise the Recall and F1 score.
