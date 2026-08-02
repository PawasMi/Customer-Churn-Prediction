# 📊 Customer Churn Prediction | Machine Learning Project

A **production-style Machine Learning system** that predicts customer churn using customer demographics, account information, and service usage patterns.

The project implements a complete end-to-end Machine Learning workflow including data analysis, preprocessing, model training, evaluation, model serialization, and deployment using **Streamlit**.

The objective is to help businesses identify customers who are likely to leave and take proactive retention actions using data-driven predictions.

---

# 🚀 Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing existing customers directly impacts revenue and growth.

This project builds a classification-based ML solution that analyzes customer behavior and predicts churn probability.

The system follows a modular and scalable structure similar to real-world ML projects.

---

# ✨ Key Features

✅ End-to-end Machine Learning Pipeline
✅ Data Cleaning and Preprocessing
✅ Feature Engineering
✅ Classification Model Training
✅ Model Evaluation using Performance Metrics
✅ Modular Python Code Architecture
✅ Saved Trained ML Model
✅ Streamlit Web Application
✅ Ready for Deployment

---

# 🏗️ Project Architecture

```
Customer-Churn-Prediction
│
├── data/
│   └── telco_customer_churn.csv
│
├── models/
│   └── model.pkl
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
│
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🔄 Machine Learning Workflow

```
Dataset
   ↓
Data Loading
   ↓
Exploratory Data Analysis
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Data Preprocessing
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Saving
   ↓
Prediction
   ↓
Deployment
```

---

# 🛠️ Tech Stack

## Programming Language

* Python

## Data Processing

* Pandas
* NumPy

## Machine Learning

* Scikit-learn

## Data Visualization

* Matplotlib
* Seaborn

## Model Deployment

* Streamlit

## Model Serialization

* Joblib

## Development Tools

* Jupyter Notebook
* VS Code
* Git & GitHub

---

# 🤖 Machine Learning Models

The project experiments with multiple classification algorithms:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

The final model is selected based on evaluation performance.

---

# 📈 Model Evaluation

The trained model is evaluated using industry-standard classification metrics:

| Metric           | Description                            |
| ---------------- | -------------------------------------- |
| Accuracy         | Overall prediction correctness         |
| Precision        | Correctly predicted churn customers    |
| Recall           | Ability to identify actual churn cases |
| F1 Score         | Balance between Precision and Recall   |
| Confusion Matrix | Prediction error analysis              |

---

# 📂 Project Components

## 📓 Notebook

`Customer_Churn_Prediction.ipynb`

Used for:

* Data exploration
* Data visualization
* Feature analysis
* Model experimentation

## ⚙️ Source Code

### data_loader.py

Responsible for:

* Loading dataset
* Data validation
* Initial data checks

### preprocessing.py

Handles:

* Missing value treatment
* Feature transformation
* Encoding
* Data preparation

### train_model.py

Responsible for:

* Model training
* Model selection
* Saving trained model

### evaluate.py

Performs:

* Model evaluation
* Performance calculation
* Metrics generation

### predict.py

Handles:

* Loading saved model
* Making predictions on new customer data

## 🌐 app.py

Streamlit-based web application that provides:

* User input interface
* Real-time churn prediction
* Prediction results

---

# 💻 Installation & Setup

## Clone Repository

```bash
git clone https://github.com/yourusername/Customer-Churn-Prediction.git
```

## Navigate to Project

```bash
cd Customer-Churn-Prediction
```

## Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Train Model

```bash
python src/train_model.py
```

This will:

* Load dataset
* Apply preprocessing
* Train ML model
* Save `model.pkl`

---

## Evaluate Model

```bash
python src/evaluate.py
```

---

## Run Streamlit Application

```bash
streamlit run app.py
```

---

# 🎯 Business Impact

This ML solution helps organizations:

✔ Identify customers at risk of churn
✔ Improve customer retention strategies
✔ Reduce revenue loss
✔ Make data-driven business decisions

---

# 📚 Learning Outcomes

Through this project, I gained practical experience in:

* Building end-to-end ML pipelines
* Writing clean modular Python code
* Data preprocessing techniques
* Classification algorithms
* Model evaluation
* Model deployment
* Industry-style project structuring

---

# 🔮 Future Improvements

* Hyperparameter optimization
* XGBoost / LightGBM integration
* Model monitoring
* REST API deployment using FastAPI
* Cloud deployment
* Automated ML pipeline (CI/CD)

---

# 👨‍💻 Author

## Pawas Raj Mishra

B.Tech Information Technology Student

Interested in:

* Machine Learning
* Data Science
* Artificial Intelligence
* Full Stack Development

---

# 🔗 Connect With Me

LinkedIn:
https://www.linkedin.com/in/pawas-mishra-378996381/

LeetCode:
https://leetcode.com/u/Pawas_6/

X (Twitter):
https://x.com/Raj_Pawas615

---

⭐ If you found this project useful, consider giving it a star!  
