"""A beginner-friendly Iris flower classification project.

Run with: python main.py
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def load_data():
    """Load the Iris dataset included with scikit-learn."""
    iris = load_iris()
    return iris.data, iris.target, iris.target_names, iris.feature_names


def build_model():
    """Create a preprocessing + classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=300, random_state=42)),
        ]
    )


def train_model(X_train, y_train):
    """Train the model using the training data only."""
    model = build_model()
    model.fit(X_train, y_train)
    return model


def main():
    X, y, target_names, feature_names = load_data()

    # Keep test data separate so it is not used during model training.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    print("IRIS FLOWER CLASSIFIER")
    print("-" * 40)
    print(f"Dataset features: {', '.join(feature_names)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    # Example: sepal length, sepal width, petal length, petal width (cm).
    example_flower = [[5.1, 3.5, 1.4, 0.2]]
    predicted_class = model.predict(example_flower)[0]
    print("Example prediction:")
    print(f"Measurements: {example_flower[0]}")
    print(f"Predicted species: {target_names[predicted_class]}")


if __name__ == "__main__":
    main()
