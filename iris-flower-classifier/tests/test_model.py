"""Basic tests for the Iris classifier."""

from main import build_model, load_data, train_model


def test_dataset_has_150_rows_and_four_features():
    X, y, target_names, feature_names = load_data()
    assert X.shape == (150, 4)
    assert y.shape == (150,)
    assert len(target_names) == 3
    assert len(feature_names) == 4


def test_model_can_train_and_predict():
    X, y, _, _ = load_data()
    model = train_model(X[:120], y[:120])
    predictions = model.predict(X[120:])
    assert len(predictions) == 30
    assert set(predictions).issubset({0, 1, 2})


def test_pipeline_contains_scaler_and_classifier():
    model = build_model()
    assert "scaler" in model.named_steps
    assert "classifier" in model.named_steps
