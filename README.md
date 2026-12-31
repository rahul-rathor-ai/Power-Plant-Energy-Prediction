# ⚡ Energy Consumption Prediction Using Machine Learning

## 📌 Project Overview
This project focuses on predicting electrical energy output using machine learning regression algorithms. Multiple models are trained and evaluated to identify the model with the best predictive performance.

## 📊 Dataset
- **Total Records:** 9,568
- **Features:** 4
- **Target Variable:** PE (Net Electrical Energy Output)

**Input Features:**
- AT – Ambient Temperature
- V – Exhaust Vacuum
- AP – Ambient Pressure
- RH – Relative Humidity

## 🤖 Machine Learning Models
The following regression models are implemented and compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors (KNN)
5. XGBoost Regressor
6. Support Vector Regressor (SVR)
7. Artificial Neural Network (ANN)

## 🔍 Methodology
- Data loading and exploration
- Feature and target separation
- Train-test split (80:20)
- Feature scaling using StandardScaler
- Model training and hyperparameter tuning using GridSearchCV
- Model evaluation using R² Score and MSE
- Comparison of training and testing performance

## 📈 Results

| Model | Testing R² Score |
|---|---:|
| Linear Regression | 93.15% |
| Decision Tree | 94.18% |
| Random Forest | 96.48% |
| KNN | 95.22% |
| XGBoost | **96.88%** |
| SVR | 94.72% |
| ANN | 93.20% |

🏆 **Best Performing Model:** XGBoost Regressor with a testing R² score of approximately 96.88%.

## 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- XGBoost
- PyTorch
- Jupyter Notebook

## 🎯 Conclusion
Different regression algorithms were evaluated for energy output prediction. XGBoost achieved the highest testing R² score among the implemented models, demonstrating strong predictive performance on the test dataset.

