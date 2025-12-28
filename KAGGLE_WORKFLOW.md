# 🔄 Kaggle ↔ Local Workflow Guide

This guide explains how to use Kaggle for training and your local machine for inference and feedback generation.

## Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    💻 LOCAL MACHINE                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Raw Data    │───▶│ Preprocessing│───▶│ Upload to    │  │
│  │  (Datasets)  │    │              │    │ Kaggle       │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                 │           │
│  ┌──────────────┐    ┌──────────────┐           │           │
│  │  Feedback    │◀───│  Download    │◀──────────┼───────┐   │
│  │  Generation  │    │  Checkpoint  │           │       │   │
│  └──────────────┘    └──────────────┘           │       │   │
└─────────────────────────────────────────────────┼───────┼───┘
                                                  │       │
┌─────────────────────────────────────────────────┼───────┼───┐
│                    ☁️ KAGGLE                    │       │   │
│                                                 ▼       │   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Dataset     │───▶│  Training    │───▶│  Save        │  │
│  │  (Input)     │    │  Notebook    │    │  Checkpoint  │──┘
│  └──────────────┘    └──────────────┘    └──────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Phase 1: Local Preprocessing

### Step 1.1: Install Dependencies

```bash
cd BalletAI
pip install -r requirements.txt
```

### Step 1.2: Run Preprocessing

```bash
python src/preprocessing/preprocess.py --config configs/preprocessing.yaml
```

This will:
- Load raw data from `raw/AIST_plusplus`, `raw/FineDance`, `raw/ImperialDance`
- Normalize to unified 25-joint format
- Root-center, scale-normalize, orient-normalize
- Resample to 90 frames
- Save processed tensors to `data/processed/`

### Step 1.3: Verify Preprocessing

```bash
python -c "import numpy as np; d = np.load('data/processed/combined/train.npy'); print(f'Shape: {d.shape}')"
# Expected: Shape: (N, 90, 25, 3)
```

---

## Phase 2: Upload to Kaggle

### Step 2.1: Setup Kaggle API

1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings)
2. Scroll to "API" section
3. Click "Create New Token" to download `kaggle.json`
4. Place it in `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

```bash
# Set permissions (Linux/Mac)
chmod 600 ~/.kaggle/kaggle.json
```

### Step 2.2: Create Dataset

```bash
# Upload processed data as a Kaggle dataset
python scripts/upload_to_kaggle.py --dataset-name ballet-motion-processed
```

Or manually:
1. Go to [Kaggle Datasets](https://www.kaggle.com/datasets)
2. Click "New Dataset"
3. Upload `data/processed/` folder
4. Name it: `ballet-motion-processed`

### Step 2.3: Upload Pretrained Weights (Optional)

If you have CTR-GCN pretrained weights:
```bash
kaggle datasets create -p pretrained/ -r zip
```

---

## Phase 3: Kaggle Training

### Step 3.1: Create New Notebook

1. Go to [Kaggle Notebooks](https://www.kaggle.com/code)
2. Click "New Notebook"
3. Enable GPU: Settings → Accelerator → GPU T4 x2

### Step 3.2: Add Your Datasets

In the notebook sidebar:
1. Click "Add data"
2. Search for your `ballet-motion-processed` dataset
3. Add CTR-GCN pretrained weights if uploaded

### Step 3.3: Training Code

```python
# Cell 1: Setup
import sys
sys.path.append('/kaggle/input/ballet-motion-processed/src')

import tensorflow as tf
import numpy as np
from pathlib import Path

# Verify GPU
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")

# Paths
DATA_PATH = Path("/kaggle/input/ballet-motion-processed")
OUTPUT_PATH = Path("/kaggle/working")

# Cell 2: Load Data
train_data = np.load(DATA_PATH / "processed/combined/train.npy")
val_data = np.load(DATA_PATH / "processed/combined/val.npy")

print(f"Train shape: {train_data.shape}")
print(f"Val shape: {val_data.shape}")

# Cell 3: Create Dataset
batch_size = 32

train_dataset = tf.data.Dataset.from_tensor_slices(train_data)
train_dataset = train_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices(val_data)
val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# Cell 4: Build Model
from src.models.ballet_analyzer import BalletMotionAnalyzer

model = BalletMotionAnalyzer(num_poses=20)

# Build model with sample input
sample_input = tf.zeros((1, 90, 25, 3))
_ = model(sample_input)
model.summary()

# Cell 5: Training
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer)

# Custom training loop or model.fit()
epochs = 100
for epoch in range(epochs):
    for batch in train_dataset:
        with tf.GradientTape() as tape:
            outputs = model(batch, training=True)
            # Compute loss based on self-supervised task
            loss = compute_loss(outputs, batch)
        
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    # Save checkpoint every 10 epochs
    if (epoch + 1) % 10 == 0:
        model.save_weights(OUTPUT_PATH / f"checkpoint_epoch_{epoch+1}.weights.h5")
        print(f"Epoch {epoch+1}: Saved checkpoint")

# Cell 6: Save Final Model
model.save(OUTPUT_PATH / "ballet_model_final")
model.save_weights(OUTPUT_PATH / "ballet_model_final.weights.h5")
print("Training complete! Model saved.")
```

### Step 3.4: Run and Save

1. Click "Run All"
2. Wait for training to complete
3. Checkpoints are saved in `/kaggle/working/`
4. After notebook finishes, output files are available for download

---

## Phase 4: Download Checkpoints

### Option A: Manual Download

1. After notebook run completes, go to "Output" tab
2. Download `ballet_model_final.weights.h5`
3. Place in `checkpoints/final/` locally

### Option B: Kaggle CLI

```bash
# List notebook outputs
kaggle kernels output <your-username>/<notebook-name> -p checkpoints/final/
```

### Option C: From Notebook Output

```python
# In your Kaggle notebook, create a downloadable zip
import shutil
shutil.make_archive('/kaggle/working/checkpoints', 'zip', '/kaggle/working/')
```

---

## Phase 5: Local Inference

### Step 5.1: Load Model

```python
import tensorflow as tf
from src.models.ballet_analyzer import BalletMotionAnalyzer

# Create model
model = BalletMotionAnalyzer(num_poses=20)

# Build with sample input
sample = tf.zeros((1, 90, 25, 3))
_ = model(sample)

# Load trained weights
model.load_weights("checkpoints/final/ballet_model_final.weights.h5")
print("Model loaded!")
```

### Step 5.2: Run Inference

```python
import numpy as np

# Load user's dance motion
user_motion = np.load("user_dance.npy")  # Shape: (90, 25, 3)
user_motion = np.expand_dims(user_motion, axis=0)  # Add batch dim

# Run inference
outputs = model(user_motion, training=False)

print(f"Quality scores: {outputs['quality_scores'].numpy()}")
print(f"Joint deviations shape: {outputs['joint_deviations'].shape}")
```

### Step 5.3: Generate Feedback

```bash
python -m src.evaluation.feedback_generator \
    --checkpoint checkpoints/final/ballet_model_final.weights.h5 \
    --input user_dance.npy \
    --use-llm
```

---

## Tips & Troubleshooting

### Kaggle Session Timeout

- Free tier: 12 hours max runtime
- Save checkpoints frequently (every 10-20 epochs)
- Use `model.save_weights()` for smaller files

### GPU Memory Issues

```python
# Reduce batch size
batch_size = 16  # or 8 if still OOM

# Enable memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### Resume Training

```python
# Load previous checkpoint
model.load_weights("/kaggle/input/your-previous-output/checkpoint_epoch_50.weights.h5")

# Continue training from epoch 51
for epoch in range(50, 100):
    # ... training code ...
```

### Large Dataset Upload

For datasets > 100GB:
```bash
# Split into multiple parts
split -b 20G data.zip data_part_

# Upload each part separately
kaggle datasets create -p part1/ -r zip
```

---

## File Locations Summary

| What | Local Path | Kaggle Path |
|------|------------|-------------|
| Raw data | `raw/` | N/A (preprocess locally) |
| Processed data | `data/processed/` | `/kaggle/input/ballet-motion-processed/` |
| Pretrained | `pretrained/` | `/kaggle/input/ctrgcn-pretrained/` |
| Checkpoints | `checkpoints/` | `/kaggle/working/` |
| Source code | `src/` | `/kaggle/input/ballet-motion-processed/src/` |
