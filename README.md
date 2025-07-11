# Smart Grid Stability and Electrical Fault Detection/Classification

This notebook demonstrates a complete workflow for:
- **Stability classification** of a smart grid system
- **Electrical fault detection** (is there a fault?)
- **Electrical fault type classification** (what kind of fault?)

using Artificial Neural Networks (ANNs) with Keras/TensorFlow.

---

## Table of Contents
- [Overview](#overview)
- [Datasets](#datasets)
- [Stability Classification](#stability-classification)
- [Fault Detection](#fault-detection)
- [Fault Type Classification](#fault-type-classification)
- [Model Usage](#model-usage)
- [Key Results](#key-results)

---

## Overview
This notebook covers the end-to-end process of:
1. **Loading and exploring datasets** for grid stability and electrical faults
2. **Preprocessing** (correlation analysis, normalization)
3. **Building and training ANN models** for:
   - Grid stability (binary classification)
   - Fault detection (binary classification)
   - Fault type classification (multiclass classification)
4. **Evaluating models** (accuracy, confusion matrix, classification report)
5. **Saving and using trained models** for prediction

---

## Datasets
- **Smart Grid Stability**: `smart_grid_stability_augmented.csv`
  - Features: tau1, tau2, tau3, tau4, p1, p2, p3, p4, g1, g2, g3, g4
  - Target: `stabf` (stable/unstable)
- **Fault Detection**: `detect_dataset.csv`
  - Features: Ia, Ib, Ic, Va, Vb, Vc
  - Target: `Output (S)` (0: No Fault, 1: Fault)
- **Fault Type Classification**: `classData.csv`
  - Features: Ia, Ib, Ic, Va, Vb, Vc, G, C, B, A
  - Target: Fault type (mapped from G, C, B, A)

---

## Stability Classification
- **Goal**: Predict if the grid is stable or unstable.
- **Steps**:
  1. Load and clean data, map labels to 0/1
  2. Visualize feature correlations
  3. Split into train/test sets
  4. Standardize features
  5. Build ANN:
     - Input: 12 features
     - Layers: Dense(64, relu) + Dropout(0.3) → Dense(32, relu) + Dropout(0.3) → Dense(1, sigmoid)
  6. Train for 50 epochs
  7. Evaluate: accuracy, confusion matrix, classification report
- **Result**: Achieved ~96% accuracy on test data.

---

## Fault Detection
- **Goal**: Detect if a fault is present (binary classification).
- **Steps**:
  1. Load and clean data
  2. Visualize feature correlations
  3. Split into train/test sets
  4. Standardize features
  5. Build ANN:
     - Input: 6 features
     - Layers: Dense(64, relu) + Dropout(0.3) → Dense(32, relu) + Dropout(0.3) → Dense(1, sigmoid)
  6. Train for 20 epochs
  7. Evaluate: accuracy, confusion matrix, classification report
  8. Save model as `fault_detection_model.h5`
- **Result**: Achieved high accuracy (>96%) on test data.

---

## Fault Type Classification
- **Goal**: Classify the type of electrical fault (multiclass: 0-5)
- **Fault Types**:
  - 0: No Fault
  - 1: LG Fault (Line-Ground)
  - 2: LL Fault (Line-Line)
  - 3: LLG Fault (Line-Line-Ground)
  - 4: LLL Fault (Three Line)
  - 5: LLLG Fault (Three Line-Ground)
- **Steps**:
  1. Load and clean data
  2. Map G, C, B, A columns to fault type integer
  3. Visualize feature correlations
  4. Split into train/test sets
  5. Standardize features
  6. Build ANN:
     - Input: 6 features
     - Layers: Dense(128, relu) + Dropout(0.3) → Dense(64, relu) + Dropout(0.3) → Dense(6, softmax)
  7. Train for 50 epochs
  8. Evaluate: accuracy, confusion matrix, classification report
  9. Save model as `fault_classification_model.h5`
- **Result**: Achieved high accuracy on test data.

---

## Model Usage
### Fault Detection
```python
from tensorflow.keras.models import load_model
import numpy as np
# Load model
model = load_model('fault_detection_model.h5')
# Example input: [Ia, Ib, Ic, Va, Vb, Vc]
data = np.array([[Ia, Ib, Ic, Va, Vb, Vc]])
# Apply the same scaler as used in training
scaled = scaler.transform(data)
pred = model.predict(scaled)
print('Fault' if np.round(pred)[0][0] == 1 else 'No Fault')
```

### Fault Type Classification
```python
model = load_model('fault_classification_model.h5')
# Only run if fault detected
pred = model.predict(scaled)
fault_types = ['No Fault', 'LG Fault', 'LL Fault', 'LLG Fault', 'LLL Fault', 'LLLG Fault']
print(fault_types[np.argmax(pred)])
```

---

## Key Results & Highlights
- **All models use ANNs with dropout for regularization.**
- **Feature scaling is critical** for model performance.
- **High accuracy** achieved for all tasks (stability, fault detection, fault classification).
- **Confusion matrices and classification reports** are used for detailed evaluation.
- **Models are saved and can be loaded for real-time prediction.**

---

## Requirements
- Python 3.x
- pandas, numpy, matplotlib, seaborn
- scikit-learn
- tensorflow/keras

---

## Citation
If you use this notebook or models, please cite the original dataset sources and this repository. 
