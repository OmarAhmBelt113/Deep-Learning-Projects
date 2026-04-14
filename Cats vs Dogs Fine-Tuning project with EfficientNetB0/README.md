## 🐾 Featured Project: Cats vs. Dogs Fine-Tuning (EfficientNetB0)

This project focuses on binary image classification using **Transfer Learning**. By leveraging the pre-trained weights of **EfficientNetB0**, I achieved near-perfect accuracy on the Microsoft Cats vs. Dogs dataset.

### 📊 Performance Summary
| Metric | Result |
| :--- | :--- |
| **Validation Accuracy** | **99.38%** |
| **Validation Loss** | **0.0226** |
| **Epochs to Converge** | 6-10 Epochs |
| **Hardware** | Dual Tesla T4 GPUs |

### 📁 Project Structure
- [cats-vs-dogs-efficientnet/](./cats-vs-dogs-efficientnet/)
    - `Notebooks/`: Contains the step-by-step experimentation and training logic.
    - `main.py`: Inference script for testing the model on new images.
    - `test_images/`: Sample images for quick verification.
    - `best_trained_model.keras`: The optimized model weights.
---

### 🛠️ Key Implementation Details
* **Model:** EfficientNetB0 (ImageNet weights) with a custom GlobalAveragePooling and Dense head.
* **Optimization:** Used `ReduceLROnPlateau` to lower the learning rate when validation loss stalled, and `EarlyStopping` to prevent overfitting.
* **Data Augmentation:** Applied real-time rotations, shears, and flips to the training set to ensure the model generalizes to different image qualities.

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/OmarAhmBelt113/Deep-Learning-Projects.git](https://github.com/OmarAhmBelt113/Deep-Learning-Projects.git)
   ```

   cd Deep-Learning-Projects/cats-vs-dogs-efficientnet
Install dependencies:

```
pip install -r requirements.txt
```
Run Inference:
To test the model on a random image from the test folder:

```bash
python main.py
