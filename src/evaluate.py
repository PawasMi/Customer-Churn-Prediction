"""
Model evaluation module.
"""

import logging

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from data_loader import load_data
from preprocessing import preprocess_data

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def evaluate_model(data_path: str, model_path: str) -> None:
    """
    Evaluate the trained customer churn prediction model.
    """

    # Load dataset
    df = load_data(data_path)

    # Preprocess dataset
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)

    # Load trained pipeline
    model = joblib.load(model_path)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    logger.info(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix\n")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":

    evaluate_model(
        "data/telco_customer_churn.csv",
        "models/model.pkl",
    )