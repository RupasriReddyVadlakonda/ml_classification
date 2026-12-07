import numpy as np 
import pandas as pd 
from sklearn.neighbors import KNeighborsClassifier
# sklearn is package, KNeighborsClassifier is class
from sklearn.model_selection import train_test_split
# train_test_split it is used to divide given dataset as four folders for validation
from sklearn.metrics import accuracy_score,confusion_matrix, classification_report
# to convert infinite continuous into scaling below method is used
from sklearn.preprocessing import StandardScaler
# converts continuous data into 
data = pd.read_csv("/home/workspace/my-project/KNN/student_results_KNN (1).csv")
print(data.head())

x=data[["hours_studied","attendance"]]
y=data["result"]
print(y.head())
# DIVIDE GIVEN DATASET AS 4 FOLDERS FOR CROSS VALIDATION USING train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
#print("\nTrain shape")
#print(x_train.shape)
#print("\nTest shape")
#print(x_test.shape)
#print(x_test.ndim)

#Feature Scaling - If certain columns or features are infinite or continuous
scaler = StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
print(x_train_scaled)
x_test_scaled=scaler.fit_transform(x_test)
print("x_test: ",x_test_scaled)

"""
1. Handling Missing Data

Real-world datasets almost always have blank cells or NaN (Not a Number) values. Most machine learning algorithms will throw an error if you feed them missing values.
• Dropping: If a row or column is missing almost all its data, you can delete it. However, deleting too much data means losing valuable information.
• Imputation: You can fill in the blanks using educated guesses. For numbers, we often fill blanks with the mean (average) or median (middle value). For text categories, we use the mode (most frequent value).

2. Encoding Categorical Data

Machine learning models are just giant math equations. They do not understand text words like "Red", "Blue", or "Manager". You must convert text categories into numbers.
• Label Encoding: Assigns each category a number, such as Low = 0, Medium = 1, High = 2. Use this only when the categories have a natural ranking or order.
• One-Hot Encoding: Creates a new binary column (0 or 1) for each category. Use this when there is no natural order, such as cities ("New York", "London", "Tokyo"), so the model does not accidentally assume Tokyo is "greater than" New York.

3. Feature Scaling

We touched on this earlier with your salary example. When your dataset has columns with wildly different ranges—like Age (18 to 65) and Salary (30,000 to 200,000)—the model might falsely assume Salary is more important simply because the numbers are bigger.
• Normalization (MinMaxScaler): Squishes all values into a strict range between 0 and 1.
• Standardization (StandardScaler): Centers the data around a mean of 0 with a standard deviation of 1. This is generally preferred when your data follows a normal bell-curve distribution.

4. Handling Outliers

Outliers are extreme values that sit far away from the rest of your data, like a person listed as 250 years old or an executive making $50 million in a dataset of entry-level workers.
• Why it matters: Outliers can heavily skew your model's math and ruin its predictions.
• How to fix it: You can cap extreme values at a certain threshold, delete obvious data-entry errors, or use scalers like RobustScaler that ignore extreme highs and lows.

5. Splitting the Data (The Golden Rule)

Before you apply any scaling or imputation, you must split your data into a Training Set (usually 80%) and a Testing Set (usually 20%).
• Preventing Data Leakage: You must fit your preprocessing tools only on the training data, then apply those rules to the test data. If you calculate averages or maximums using the whole dataset first, your model gets a sneak peek at the test answers, which leads to overly optimistic test scores and poor real-world performance.
"""
model = KNeighborsClassifier()
model.fit(x_train_scaled,y_train)
print("KNN trained successfully")
y_pred=model.predict(x_test_scaled)
cm=confusion_matrix(y_test,y_pred)
print("confusion_matrix: ",cm)
print("Metrics Report")
print(classification_report(y_test,y_pred))
