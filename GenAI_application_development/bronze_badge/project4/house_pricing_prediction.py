"""
4. write a python program to draw the 3d plot for the model developed for 
  house price prediction using suitable python based 3d plotting 
  libraries
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load the housing data
# The file is space-separated without headers
column_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 
                'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']
                
data = pd.read_csv('housing.csv', sep='\s+', names=column_names, header=None)

# Select 2 important features for 3D visualization
# RM = average number of rooms per dwelling
# LSTAT = percentage of population considered lower status
# MEDV = median value of owner-occupied homes (target)
X = data[['RM', 'LSTAT']].values
y = data['MEDV'].values

# Train a linear regression model
model = LinearRegression()
model.fit(X, y)

# Create a mesh grid for the 3D surface
rm_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
lstat_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
rm_mesh, lstat_mesh = np.meshgrid(rm_range, lstat_range)

# Predict prices for the mesh grid
X_mesh = np.c_[rm_mesh.ravel(), lstat_mesh.ravel()]
price_pred = model.predict(X_mesh).reshape(rm_mesh.shape)

# Create 3D plot
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot the regression surface
surf = ax.plot_surface(rm_mesh, lstat_mesh, price_pred, 
                       alpha=0.6, cmap='viridis', edgecolor='none')

# Plot actual data points
scatter = ax.scatter(X[:, 0], X[:, 1], y, 
                    c=y, cmap='plasma', s=20, alpha=0.7, edgecolors='black')

# Labels and title
ax.set_xlabel('Average Rooms (RM)', fontsize=12, labelpad=10)
ax.set_ylabel('Lower Status % (LSTAT)', fontsize=12, labelpad=10)
ax.set_zlabel('Median Home Value ($1000s)', fontsize=12, labelpad=10)
ax.set_title('3D Linear Regression: Boston Housing Price Prediction', 
             fontsize=14, fontweight='bold', pad=20)

# Add colorbars
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Predicted Price')
fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=5, label='Actual Price', pad=0.1)

# Set viewing angle
ax.view_init(elev=25, azim=45)

# Add grid
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('housing_price_3d_plot.png', dpi=150, bbox_inches='tight')
print("3D plot saved as 'housing_price_3d_plot.png'")

# Print model information
print("\n" + "="*50)
print("Boston Housing Price Prediction - 3D Model")
print("="*50)
print(f"Features used:")
print(f"  - RM (Average Rooms): {X[:, 0].min():.2f} to {X[:, 0].max():.2f}")
print(f"  - LSTAT (Lower Status %): {X[:, 1].min():.2f} to {X[:, 1].max():.2f}")
print(f"\nTarget: MEDV (Median Home Value)")
print(f"  Range: ${y.min():.1f}k to ${y.max():.1f}k")
print(f"\nModel Coefficients:")
print(f"  RM coefficient: {model.coef_[0]:.4f}")
print(f"  LSTAT coefficient: {model.coef_[1]:.4f}")
print(f"  Intercept: {model.intercept_:.4f}")
print(f"\nInterpretation:")
print(f"  - Each additional room adds ~${model.coef_[0]:.2f}k to home value")
print(f"  - Each 1% increase in lower status decreases value by ~${abs(model.coef_[1]):.2f}k")
print("="*50)
