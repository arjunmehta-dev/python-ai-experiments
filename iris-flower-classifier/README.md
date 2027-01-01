# Iris Flower Classifier

A small beginner-friendly machine learning project built with **Python** and **scikit-learn**. It trains a model to classify an Iris flower into one of three species using four flower measurements.

## What this project does

- Loads the Iris dataset that is included with scikit-learn.
- Splits the data into training and test sets.
- Scales the measurements and trains a Logistic Regression classifier in a `Pipeline`.
- Reports accuracy and a classification report on the held-out test set.
- Predicts the species for one example flower.

## Project structure

```text
iris-flower-classifier/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── tests/
    └── test_model.py
```

## Requirements

- Python 3.9 or newer
- pip

## Run the project

1. Open a terminal in this project folder.
2. (Recommended) Create and activate a virtual environment:

   **Windows**
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependency:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Run the classifier:
   ```bash
   python main.py
   ```

## Run the tests (optional)

Install pytest and run the tests:

```bash
python -m pip install pytest
python -m pytest
```

## What to learn from this project

- Features and labels in supervised learning
- Training data versus test data
- Why preprocessing should be part of a scikit-learn `Pipeline`
- Logistic Regression for classification
- Accuracy and classification reports

## Dataset

The project uses scikit-learn's built-in Iris dataset, originally introduced by Ronald Fisher. The dataset contains 150 samples, four numeric features, and three Iris species. No separate dataset download is required.

## Possible next improvements

- Compare Logistic Regression with a Decision Tree or Random Forest.
- Add a confusion matrix.
- Experiment with cross-validation.
- Try different test-set sizes and compare the results.

## License

This project is provided for learning and educational use. You may adapt it for your own experiments.
