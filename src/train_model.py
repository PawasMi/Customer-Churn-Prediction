"""
Model training module.
"""

import logging
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from data_loader import load_data
from preprocessing import preprocess_data

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def train_model(data_path: str) -> Pipeline:
    """
    Train and save the customer churn prediction model.
    """

    # Load dataset
    df = load_data(data_path)

    # Preprocess dataset
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    # Create ML pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Train model
    model.fit(X_train, y_train)

    logger.info("Model training completed successfully.")

    # Save trained pipeline
    model_path = Path("models/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    logger.info("Model saved successfully.")

    return model


if __name__ == "__main__":

    train_model("data/telco_customer_churn.csv")