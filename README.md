# Housing Price Prediction

A simple machine learning pipeline that predicts median house values using the classic California housing dataset. Built with scikit-learn's `RandomForestRegressor`.

## How It Works

The script (`main.py`) operates in two phases, controlled by whether a trained model already exists on disk:

### 1. Training Phase (runs if `model.pkl` doesn't exist)
- Loads `housing.csv`
- Creates an income category bin (`income_cat`) to enable stratified sampling
- Splits the data using `StratifiedShuffleSplit` (80% train / 20% test), preserving the income distribution across both sets
- Saves the test split as `input.csv` (used later for inference)
- Builds a preprocessing pipeline:
  - **Numerical features** — median imputation + standard scaling
  - **Categorical feature** (`ocean_proximity`) — one-hot encoding
- Trains a `RandomForestRegressor` on the transformed training data
- Saves the trained model (`model.pkl`) and preprocessing pipeline (`pipeline.pkl`) using `joblib`

### 2. Inference Phase (runs if `model.pkl` already exists)
- Loads the saved model and pipeline
- Reads `input.csv`
- Transforms the input using the saved pipeline
- Predicts `median_house_value`
- Saves the results to `output.csv`

## Project Structure

```
.
├── main.py           # Training + inference script
├── housing.csv        # Source dataset
├── input.csv           # Test split (generated during training / used for inference)
├── output.csv         # Predictions (generated during inference)
├── model.pkl            # Trained RandomForestRegressor
├── pipeline.pkl        # Fitted preprocessing pipeline
└── README.md
```

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- joblib

Install dependencies:
```bash
pip install pandas numpy scikit-learn joblib
```

## Usage

Run the script:
```bash
python main.py
```

- **First run:** trains the model on `housing.csv` and saves `model.pkl` + `pipeline.pkl`.
- **Subsequent runs:** since `model.pkl` already exists, the script skips training and instead runs inference on `input.csv`, producing `output.csv`.

> To retrain from scratch, delete `model.pkl` (and `pipeline.pkl`) before running the script again.

## Notes

- The dataset is expected to have a `median_income` column (used for stratified binning) and an `ocean_proximity` categorical column, consistent with the standard California housing dataset.
- Random state is fixed (`random_state=42`) for reproducible train/test splits and model training.
