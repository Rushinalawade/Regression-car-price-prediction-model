🚗 Car Price Prediction – Regression Model

📌 Project Overview

This project focuses on predicting the selling price of used cars using Machine Learning regression techniques. The dataset was extracted from the Cars24 website using web scraping techniques and processed for predictive modeling.

The goal of this project is to build and compare multiple regression models to determine the most accurate approach for car price prediction.

🌐 Data Collection

Data was scraped from the Cars24 website

Web scraping was performed using BeautifulSoup

Raw data was extracted in HTML format and converted into a structured dataset

Data cleaning and preprocessing were done using Python (Pandas, NumPy)

📊 Dataset Features

The dataset includes the following features:

Brand

Model

Model Type

Body Type

Number of Owners

Kilometers Driven

Transmission

Fuel Type

Seating Capacity

Target Variable: Car Price

🧹 Data Preprocessing

The following preprocessing steps were applied:

Handling missing values

Data type conversions

Feature encoding

Feature scaling

⚙️ Feature Engineering

Different encoding and scaling techniques were applied:

Target Encoder → Applied on high-cardinality categorical features

One Hot Encoder → Applied on nominal categorical features

Standard Scaler → Applied to numerical features

All preprocessing steps were integrated using a proper pipeline to avoid data leakage.


🤖 Machine Learning Models Used

The following regression models were implemented and compared:

Linear Regression

Decision Tree Regressor

Random Forest Regressor

📈 Model Evaluation Metrics

The models were evaluated using:

Mean Squared Error (MSE)

Mean Absolute Error (MAE)

R² Score (Coefficient of Determination)

Performance comparison was done to determine the best model based on error reduction and explanatory power.

🏆 Results

Linear Regression provided a baseline performance.

Decision Tree improved non-linear relationship capture.

Random Forest Regressor achieved the best performance among all models due to ensemble learning capability.


🛠️ Tech Stack

Python

Pandas

NumPy

BeautifulSoup

Scikit-learn

Category Encoders


📌 Key Learnings

Web scraping using BeautifulSoup

Handling high-cardinality categorical features using Target Encoding

Building ML pipelines to prevent data leakage

Comparing multiple regression algorithms

Understanding evaluation metrics for regression problems
