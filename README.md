# OceanNER

[中文文档](README_CN.md)

A BERT-based Named Entity Recognition (NER) system for ocean science domain, featuring two-stage training with MLM pre-training and CRF-enhanced sequence labeling.

## Model Architecture

- **Encoder**: 3-layer Transformer (d_model=768, 12 heads)
- **Sequence Labeling**: CRF decoder
- **Total Parameters**: 54.5M
- **Vocab Size**: 21,128 (Chinese character-level)

## Model Performance

| Metric | Value |
|--------|-------|
| Precision | 98.59% |
| Recall | 98.55% |
| F1 Score | **98.56%** |

**Entity Types**: LOC, PHE, SPE, EQU, MET, TIME, CHEM (7 categories)

## Training Pipeline

### Stage 1: MLM Pre-training
- Multi-ratio mask augmentation (10%/15%/20%)
- Cosine annealing scheduler
- Early stopping with patience=15

### Stage 2: NER Fine-tuning
- CRF sequence labeling
- Class-weighted loss for imbalanced entities
- Early stopping with patience=15

## Quick Start

### Installation

```bash
pip install torch tqdm scikit-learn matplotlib
```

### Training

```bash
# Full pipeline (MLM + NER)
python train.py

# Skip MLM, use random initialization
# Set LOAD_MLM_WEIGHTS = False in config.py
```

### Inference

After training, run inference:

```bash
python inference.py
```

**Example Output:**

```
输入：台风通过风应力直接激发表层近惯性运动，而中尺度涡旋通过改变局地涡度场调控能量的垂向传播，暖涡充当能量下传的"导管"，冷涡则形成传播屏障
识别结果：
  物理现象：['台风', '中尺度涡', '暖涡', '冷涡']
```

## Project Structure

```
oceanNER/
├── config.py          # Configuration
├── train.py           # Training script
├── inference.py       # Inference script
├── model/
│   └── bert.py        # BERT + CRF model
├── scripts/
│   ├── tokenizer.py   # Character-level tokenizer
│   └── dataset.py     # Data processing
├── data/
│   └── ocean_ner_data.jsonl
├── bert-base-chinese/
│   └── vocab.txt      # Vocabulary file
└── output/
    ├── weights/       # Model checkpoints
    ├── log/           # Training logs
    └── curve/         # Training curves
```

## Configuration

Key parameters in `config.py`:

```python
MODEL_NAME = "bert"
USE_CRF = True
LOAD_MLM_WEIGHTS = True
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-4
MAX_SEQ_LEN = 256
```

## Data Format

Input JSONL format:

```json
{"text": "北极海冰覆盖面积持续减少", "label": {"LOC": {"北极": [[0, 1]]}, "PHE": {"海冰": [[3, 4]]}}}
```

