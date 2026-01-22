"""
2. can you predict the employee attrition in an organization based on the following features. The features and the dataset are given below. use a classification model with KNN algorithm
 
Features:
Age: Age of the employee (numerical).
JobRole: The job role/position of the employee (categorical).
MonthlyIncome: Employee's monthly salary (numerical).
JobSatisfaction: A rating from 1 to 4 indicating the employee's satisfaction with the job (numerical).
YearsAtCompany: Number of years the employee has been at the company (numerical).
Attrition: Target label indicating whether the employee left the company (1 for attrition, 0 for no attrition)
 
Age,JobRole,MonthlyIncome,JobSatisfaction,YearsAtCompany,Attrition
29,Sales Executive,4800,3,4,1
35,Research Scientist,6000,4,8,0
40,Laboratory Technician,3400,2,6,0
28,Sales Executive,4300,3,3,1
45,Manager,11000,4,15,0
25,Research Scientist,3500,1,2,1
50,Manager,12000,4,20,0
30,Sales Executive,5000,2,5,0
37, Laboratory Technician,3100,2,9,0
26, Research Scientist,4500,3,2,1
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the data
data = pd.read_csv('employee_data.csv')

# Prepare features - encode categorical variable (JobRole)
le = LabelEncoder()
data['JobRole_Encoded'] = le.fit_transform(data['JobRole'])

# Features and target
X = data[['Age', 'JobRole_Encoded', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany']]
y = data['Attrition']

# Split data - using random_state=10 for better balance
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

# IMPORTANT: Scale features so MonthlyIncome doesn't dominate the distance calculation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train KNN model
# Using k=1 for very small dataset (only 8 training samples)
knn_model = KNeighborsClassifier(n_neighbors=1)
knn_model.fit(X_train_scaled, y_train)

# Make predictions on scaled test data
y_pred = knn_model.predict(X_test_scaled)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix - Employee Attrition Prediction')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['No Attrition', 'Attrition'])
plt.yticks(tick_marks, ['No Attrition', 'Attrition'])

# Add text annotations
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(conf_matrix[i, j]),
                ha="center", va="center",
                color="white" if conf_matrix[i, j] > conf_matrix.max() / 2 else "black")

plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("\nConfusion matrix saved as 'confusion_matrix.png'")