# Transformer Text Classification on AG_NEWS

A from-scratch Transformer-based text classification project implemented with PyTorch.

This project is built in an engineering-oriented workflow:
- data pipeline
- vocabulary construction
- Transformer encoder implementation
- training / evaluation / inference
- training curve visualization

Current final test accuracy: **91.18%**

---

## 1. Project Overview

This project implements a **Transformer Encoder text classifier from scratch** using PyTorch.

The dataset used is **AG_NEWS**, a 4-class English news classification dataset.

The four categories are:

- World
- Sports
- Business
- Sci/Tech

The goal is to understand the full NLP engineering pipeline, including:

- text preprocessing
- tokenization
- vocabulary building
- padding & masking
- multi-head self-attention
- Transformer encoder layers
- model training
- evaluation
- single-text inference

---

## 2. Project Structure

```text
transformer_text_classifier/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── vocab.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── infer.py
│
├── checkpoints/
│   ├── best_model.pth
│   ├── loss_curve.png
│   └── accuracy_curve.png
│
├── .data/
│   └── ag_news_csv/
│
└── README.md
```

## 3. Model Architecture

The model is implemented from scratch using a standard Transformer Encoder architecture.

### Pipeline

```
Input Text
    ↓
Tokenization
    ↓
Vocabulary Encoding
    ↓
Padding / Truncation
    ↓
Token Embedding + Positional Encoding
    ↓
Multi-Layer Transformer Encoder
    ↓
Masked Mean Pooling
    ↓
Linear Classification Head
    ↓
4-Class Logits
```

------

### Core Modules

Implemented modules:

- `TokenEmbedding`
- `PositionalEncoding`
- `MultiHeadSelfAttention`
- `PositionwiseFeedForward`
- `EncoderLayer`
- `TransformerEncoder`
- `TextClassifier`

------

## 4. Training Configuration

Main hyperparameters:

```
batch_size = 64
max_seq_len = 128
d_model = 128
nhead = 4
num_layers = 2
dim_feedforward = 256
dropout = 0.1
lr = 1e-3
num_epochs = 10
```

------

## 5. Training Results

Final performance:

```
Test Loss: 0.2707
Test Accuracy: 91.18%
```

------

### Accuracy Curve

- training accuracy increases steadily
- validation accuracy converges around 91%

The curve indicates:

- stable convergence
- mild overfitting after later epochs
- good generalization performance

------

### Loss Curve

- training loss decreases continuously
- validation loss stabilizes after epoch 6~8

This indicates the model has reached near-optimal convergence.

------

## 6. How to Run

### Train

```
python src/train.py
```

------

### Evaluate

```
python src/evaluate.py
```

------

### Inference

```
python src/infer.py
```

Example input:

```
Apple unveils new AI chip for cloud computing
```

Example output:

```
Predicted class: Sci/Tech
Confidence: 97.37%
```

------

## 7. Sample Inference Results

Examples:

```
Apple unveils new AI chip for cloud computing
→ Sci/Tech (97.37%)

Manchester United wins the final match 3-1
→ Sports (91.74%)

Tesla stock rises after strong quarterly earnings report
→ Business (95.62%)

The United Nations discusses the ongoing conflict in the Middle East
→ World (95.93%)
```

------

## 8. Learning Objectives

This project focuses on learning:

- NLP data pipeline engineering
- tensor shape transformations
- Transformer attention mechanism
- masking logic
- end-to-end training workflow
- engineering project organization

------

## 9. Future Improvements

Possible future extensions:

- use pretrained word embeddings
- replace custom tokenizer with `torchtext` / `huggingface tokenizer`
- add learning rate scheduler
- early stopping
- confusion matrix analysis
- attention visualization
- BERT-based baseline comparison

