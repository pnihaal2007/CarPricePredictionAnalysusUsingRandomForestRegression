# CarPricePredictionAnalysusUsingRandomForestRegression
This project focuses on predicting the selling price of used cars using Machine Learning techniques. It uses vehicle specifications and other details to estimate the price of a car.

The main objective is to understand how different car features influence their selling prices and build a regression model that can predict prices based on those features.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Random Forest Regression

## 📂 Dataset Description
The dataset contains information about used cars, including:
- Make and Model
- Manufacturing Year
- Kilometers Driven
- Fuel Type
- Transmission
- Engine
- Maximum Power
- Maximum Torque
- Location
- Seating Capacity
- Fuel Tank Capacity
- Price (Target Variable)

## ⚙️ Data Preprocessing
The following preprocessing techniques were performed:

1. Removed rows with missing target values.
2. Extracted numerical values from Engine, Max Power and Max Torque columns.
3. Handled missing numerical values using Median Imputation.
4. Handled missing categorical values using Most Frequent Imputation.
5. Converted categorical variables into numerical format using One-Hot Encoding.

## 🤖 Machine Learning Algorithm

**Random Forest Regression**

Random Forest Regression was used to predict used car prices. It combines multiple decision trees and generates predictions based on their outputs.

## 📈 Visualization

A comparison between actual car prices and predicted car prices is plotted to understand how closely the model's predictions match the actual values.

## 👨‍💻 Author

**P. Nihaal**

Machine Learning Enthusiast
