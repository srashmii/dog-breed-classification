# Dog Breed Classifier

Image-based dog breed prediction using transfer learning (TensorFlow 2.x and TensorFlow Hub).

---

## Contents

- **Data:** Kaggle Dog Breed Identification (10,222 train images, 120 breeds).
- **Model:** MobileNetV2 (TensorFlow Hub) as feature extractor plus a custom head.
- **Pipeline:** Load and preprocess images, one-hot labels, `tf.data` batching, train with TensorBoard and EarlyStopping, evaluate, export Kaggle-style CSVs.
- **Outputs:** Saved HDF5 models, prediction CSVs, and inference on custom images.

---

## Requirements

- Python 3.x
- TensorFlow 2.x
- TensorFlow Hub
- Keras (via `tf_keras`)
- Pandas, NumPy, Matplotlib, scikit-learn

Install dependencies:

```bash
pip install tensorflow tensorflow_hub tf_keras pandas numpy matplotlib scikit-learn
```

---

## Getting started

1. **Clone**
   ```bash
   git clone https://github.com/srashmii/dog-breed-classification.git
   cd dog-breed-classification
   ```

2. **Data**  
   Download [Kaggle Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification) and extract so the notebook can find `train/` and `labels.csv`.

3. **Run**  
   Open `DogBreedClassification.ipynb` in Jupyter and run top to bottom. You will:
   - Load and inspect the data
   - Encode labels and split train/validation
   - Preprocess and batch images
   - Build and train the MobileNetV2 model
   - Evaluate, save the model, and export prediction CSVs

---

## Project structure

| Item | Description |
|------|-------------|
| `DogBreedClassification.ipynb` | Main notebook: data, training, evaluation, export |
| `models/` | Saved HDF5 models |
| `logs/` | TensorBoard logs (if generated) |
| `labels.csv` | Sample/reference labels (replace with your Kaggle labels) |
| `*_predictions_*.csv` | Example prediction outputs |

---

## Evaluation

- **Loss:** Categorical cross-entropy.
- **Output:** Per-breed probabilities (suitable for Kaggle log loss).
- **Callbacks:** TensorBoard and EarlyStopping.

---

## License

MIT License. See `LICENSE` for details.
