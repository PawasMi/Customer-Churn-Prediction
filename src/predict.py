"""
Prediction module.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd

# Configure logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def load_model(model_path: str = "models/model.pkl"):
    """Load trained model."""
    return joblib.load(Path(model_path))


def predict(input_data: pd.DataFrame):
    """
    Predict customer churn.
    """
    model = load_model()

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    logger.info("Prediction completed successfully.")

    return prediction, probability

if __name__ == "__main__":

    sample = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["Fiber optic"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["Yes"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.35],
        "TotalCharges": [844.20]
    })

    prediction, probability = predict(sample)

    print("Prediction :", prediction[0])
    print("Probability:", probability[0][1])