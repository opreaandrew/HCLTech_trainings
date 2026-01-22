"""
1. Can you build a multivariate linear regression model that can predict the product sales based on the advertising budget allocated to different channels.
The features are TV Budget ($),Radio Budget ($),Newspaper Budget ($) and the output is Sales (units)
 
The dataset is give below
 
TV Budget ($),Radio Budget ($),Newspaper Budget ($),Sales (units)
230.1,37.8,69.2,22.1
44.5,39.3,45.1,10.4
17.2,45.9,69.3,9.3
151.5,41.3,58.5,18.5
180.8,10.8,58.4,12.9
8.7,48.9,75.0,7.2
57.5,32.8,23.5,11.8
120.2,19.6,11.6,13.2
144.1,16.0,40.3,15.6
111.6,12.6,37.9,12.2
 
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Loading data
data = pd.read_csv('advertising_data.csv')

# Prepare features (X) and target (y)
X = data[['TV Budget ($)', 'Radio Budget ($)', 'Newspaper Budget ($)']]
y = data['Sales (units)']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on test set
y_pred_test = model.predict(X_test)

# Make predictions on ALL data for visualization
y_pred_all = model.predict(X)

# Evaluate the model (on test set)
mse = mean_squared_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)

print(f"Mean Squared Error (Test Set): {mse:.4f}")
print(f"R² Score (Test Set): {r2:.4f}")
print("\nModel Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# Visualize predictions vs actual with color coding for train/test
plt.figure(figsize=(10, 6))

# Plot training data in blue
y_pred_train = model.predict(X_train)
plt.scatter(y_train, y_pred_train, alpha=0.7, s=100, c='blue', label='Training Data', edgecolors='darkblue')

# Plot test data in red
plt.scatter(y_test, y_pred_test, alpha=0.7, s=100, c='red', label='Test Data', edgecolors='darkred')

# Perfect prediction line
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='Perfect Prediction')

plt.xlabel('Actual Sales (units)', fontsize=12)
plt.ylabel('Predicted Sales (units)', fontsize=12)
plt.title('Multivariate Linear Regression: Actual vs Predicted Sales', fontsize=14)
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sales_prediction_results.png', dpi=150)
print("\nVisualization saved as 'sales_prediction_results.png'")
