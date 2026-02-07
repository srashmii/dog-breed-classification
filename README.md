# Dog Breed Classifier

A deep learning project that identifies dog breeds from images using transfer learning with TensorFlow 2.x and TensorFlow Hub.

---

## What's in this project

- **Data:** Uses the Kaggle Dog Breed Identification dataset (10,222 training images, 120 breeds).
- **Model:** MobileNetV2 from TensorFlow Hub as feature extractor, with a custom classification head.
- **Pipeline:** Loading and preprocessing images, one-hot labels, `tf.data` batching, training with TensorBoard and EarlyStopping, evaluation, and Kaggle-style submission export.
- **Outputs:** Trained models (HDF5), prediction CSVs, and support for inference on custom images.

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

## Quick start

1. **Clone the repo**
   ```bash
   git clone https://github.com/srashmii/dog-breed-classification.git
   cd dog-breed-classification
   ```

2. **Get the data**  
   Download the [Kaggle Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification) dataset and place/extract it as expected by the notebook (e.g. `train/` and `labels.csv`).

3. **Run the notebook**  
   Open `DogBreedClassification.ipynb` in Jupyter and run the cells in order. The notebook will:
   - Load and explore the dataset
   - Encode labels and build train/validation splits
   - Preprocess images and create batches
   - Build and train the MobileNetV2-based model
   - Evaluate, save the model, and generate prediction CSVs for submission or custom images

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

## Metrics and evaluation

- **Loss:** Categorical cross-entropy.
- **Output:** Probabilities over 120 breeds (e.g. for Kaggle log loss).
- **Monitoring:** TensorBoard and EarlyStopping are used during training.

---

## License

MIT License. See `LICENSE` for details.
