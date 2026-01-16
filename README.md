# House Price Prediction

## 📌 Project Overview
This project aims to predict house prices using machine learning regression techniques.
The model is trained on structured housing data containing both numerical and categorical features.

## 🎯 Problem Statement
Accurately predicting house prices helps buyers, sellers, and real estate businesses make informed decisions.
This project builds a regression model to estimate house prices based on property characteristics.

## 📂 Project Structure

house-price-prediction/
│
├── data/
│ ├── raw/ # Original dataset
│ └── processed/ # Cleaned dataset
│
├── notebooks/
│ └── EDA.ipynb # Exploratory Data Analysis
│
├── src/
│ ├── preprocessing.py
│ ├── model.py
│ └── train.py
│
├── models/
│ └── model.pkl # Trained model
│
├── requirements.txt
├── README.md
└── .gitignore


## 🧠 Algorithms Used
- Linear Regression
- Ridge Regression

## ⚙️ Tech Stack
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## 📊 Model Evaluation
- Metric used: RMSE, R² Score
- Cross-validation applied for model reliability

## 🚀 How to Run
1. Clone the repository
2. Install dependencies  
   `pip install -r requirements.txt`
3. Run the training script  
   `python src/train.py`

## 🔮 Future Improvements
- Hyperparameter tuning
- Feature selection
- Model deployment using Flask or FastAPI
