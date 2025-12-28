# 🩰 Ballet Motion Analysis System

An industry-grade skeleton-based ballet practice and feedback system using **CTR-GCN + Transformer** architecture with **natural language feedback generation**.

## 🎯 Features

- **Skeleton-based motion analysis** - No raw video processing, just efficient skeleton data
- **CTR-GCN backbone** - State-of-the-art graph convolutional network for skeleton understanding
- **Transformer temporal encoder** - Captures long-range motion dependencies
- **Quality metrics** - Smoothness, balance, symmetry scoring
- **Natural language feedback** - Rule-based templates + optional LLM polish
- **Kaggle-ready** - Designed for cloud training with local inference

## 📁 Project Structure

```
BalletAI/
├── raw/                    # Original datasets (AIST++, FineDance, Imperial)
├── data/                   # Processed data
│   ├── processed/          # Normalized tensors
│   ├── splits/             # Train/val/test splits
│   └── metadata/           # Joint mappings, stats
├── src/                    # Source code
│   ├── preprocessing/      # Data preprocessing
│   ├── models/             # CTR-GCN, Transformer
│   ├── training/           # Training utilities
│   ├── evaluation/         # Metrics & feedback
│   └── utils/              # Shared utilities
├── configs/                # Configuration files
├── pretrained/             # Pretrained model weights
├── notebooks/              # Jupyter notebooks
├── checkpoints/            # Training checkpoints
├── logs/                   # Training logs
├── scripts/                # Utility scripts
└── tests/                  # Unit tests
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/BalletAI.git
cd BalletAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Preprocessing

```bash
# Run preprocessing on all datasets
python src/preprocessing/preprocess.py --config configs/preprocessing.yaml
```

### 3. Training (Kaggle)

See `KAGGLE_WORKFLOW.md` for detailed instructions on:
- Uploading processed data to Kaggle
- Training on Kaggle notebooks
- Downloading checkpoints locally

### 4. Inference & Feedback

```bash
python -m src.evaluation.feedback_generator \
    --checkpoint checkpoints/final/ballet_model \
    --input your_dance.npy \
    --use-llm
```

## 🦴 Joint Configuration

The system uses a **25-joint skeleton** optimized for ballet:

| Body Part | Joints |
|-----------|--------|
| **Spine** | Pelvis, Spine (L/M/U), Neck, Head |
| **Arms** | Shoulders, Elbows, Wrists, Hands, Collars |
| **Legs** | Hips, Knees, Ankles, Toes |
| **Head** | Head, Nose |

## 📊 Data Format

```python
# Processed tensor shape
shape = (N, T, J, C)
# N = number of samples
# T = 90 frames (~3 seconds at 30fps)
# J = 25 joints
# C = 3 (x, y, z coordinates)
```

## 🏗️ Architecture

```
Input (B, 90, 25, 3)
    ↓
CTR-GCN Backbone (pretrained)
    ↓
Temporal Transformer (4 layers)
    ↓
Analysis Heads:
├── Quality Scores (smoothness, balance, symmetry)
├── Joint Deviations (25 × 3 correction vectors)
└── Pose Classifier (ballet vocabulary)
    ↓
Feedback Generator (templates + LLM)
    ↓
Natural Language Feedback
```

## 📈 Training Pipeline

1. **Foundation**: CTR-GCN pretrained on NTU-RGB+D
2. **Dance Pretraining**: Self-supervised on AIST++ (masked joint prediction)
3. **Ballet Fine-tuning**: FineDance + ImperialDance combined
4. **Analysis Heads**: Train quality and deviation predictors

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines first.

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN) - Channel-wise Topology Refinement Graph Convolutional Network
- [AIST++](https://google.github.io/aistplusplus_dataset/) - Large-scale dance motion dataset
- [FineDance](https://github.com/li-ronghui/FineDance) - Fine-grained dance dataset
