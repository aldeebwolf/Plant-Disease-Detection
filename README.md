# Plant Disease Detection System (Classical ML + GUI)

A lightweight, CPU-friendly desktop application for detecting **38 plant leaf disease and healthy classes** using **classical machine learning**, **handcrafted image features**, and an interactive **Tkinter GUI**—no GPU or heavy deep learning frameworks required.

---

## Key Features
- **38-Class Coverage:** Trained on the **PlantVillage** dataset across 14 crop species (Apple, Corn, Grape, Potato, Tomato, etc.).
- **Interpretable Feature Engineering (~60 features):** Extracts RGB/HSV color statistics & histograms, grayscale intensity stats, GLCM & LBP texture features, Canny/HOG/Otsu edge & shape features, Gabor filters, and Shannon entropy/energy.
- **4 Classical ML Classifiers:** Compare **Random Forest**, **SVM (RBF)**, **Gradient Boosting**, and **K-Nearest Neighbors (KNN)**.
- **No GPU Required:** Fast training on standard CPU hardware with compact serialized models (`joblib`).
- **Interactive Desktop GUI:** Built with Python & Tkinter featuring 5 tabs (Home, Dataset Management, Model Training, Leaf Analysis, Diagnosis Results) and a **2×2 matplotlib diagnostic dashboard** (top-10 probabilities, feature importance, confidence gauge, and prediction distribution).

---

## Expected Performance Comparison
| Algorithm | Expected Accuracy | Training Time | Interpretability |
| :--- | :---: | :---: | :---: |
| **Random Forest** | 90–93% | Fast (seconds) | High |
| **SVM (RBF)** | 88–92% | Slow (minutes) | Low |
| **Gradient Boosting** | 89–92% | Moderate | High |
| **KNN (k=5)** | 82–88% | Instant | Medium |

> *Note: While deep CNNs reach 97–99% on PlantVillage, this classical pipeline offers 10–50× faster training, ~100× smaller model size, and full feature interpretability[cite: 1].*

---

## System Pipeline
```text
Leaf Image → Feature Extraction (~60-dim) → StandardScaler (Z-score) → Classifier.predict_proba → Top-1 Class + Confidence + 2×2 Visualizations
```[cite: 1]

---

## Installation & Quick Start
1. **Clone the repository**
   ```bash
   git clone [https://github.com/USERNAME/plant-disease-detection.git](https://github.com/USERNAME/plant-disease-detection.git)
   cd plant-disease-detection
