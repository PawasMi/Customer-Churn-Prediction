import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load customer churn dataset.

    Parameters
    ----------
    file_path : str
        Path to dataset.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If dataset does not exist.
    """

    path = Path(file_path)

    if not path.exists():
        logger.error("Dataset not found.")
        raise FileNotFoundError(f"{file_path} does not exist.")

    df = pd.read_csv(path)

    logger.info("Dataset loaded successfully.")

    return df
if __name__ == "__main__":

    FILE_PATH = "data/telco_customer_churn.csv"

    try:
        df = load_data(FILE_PATH)

        print("\nDataset Loaded Successfully!\n")
        print(df.head())

        print("\nShape:", df.shape)

    except Exception as e:
        logger.exception(e)