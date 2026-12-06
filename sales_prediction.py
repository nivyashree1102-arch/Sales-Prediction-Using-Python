
# SALES PREDICTION USING PYTHON

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score


# Step 2: Load dataset
data = pd.read_csv("Advertising.csv", encoding="cp1252")

print("DATASET LOADED SUCCESSFULLY")
print(data.head())


# Step 3: Data cleaning
# Remove unnecessary index column
data = data.drop(columns=["Unnamed: 0"], errors="ignore")

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Fill missing numerical values if any
data = data.fillna(data.median(numeric_only=True))

print("\nCleaned Dataset:")
print(data.head())


# Step 4: Feature selection
# Advertising columns are input features
X = data[["TV", "Radio", "Newspaper"]]

# Sales is the target variable
y = data["Sales"]


# Step 5: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# Step 6: Train Linear Regression model
model = LinearRegression()

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")


# Step 7: Predict sales
y_pred = model.predict(X_test)

print("\nActual Sales vs Predicted Sales:")

results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print(results.head(10))


# Step 8: Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# Step 9: Advertising impact
importance = pd.DataFrame({
    "Advertising Platform": X.columns,
    "Impact": model.coef_
})

print("\nAdvertising Impact:")
print(importance)


# Step 10: Visualize advertising impact
plt.figure(figsize=(7, 5))

sns.barplot(
    data=importance,
    x="Advertising Platform",
    y="Impact"
)

plt.title("Advertising Impact on Sales")
plt.xlabel("Advertising Platform")
plt.ylabel("Regression Coefficient")
plt.tight_layout()
plt.show()


# Step 11: Actual vs Predicted Sales graph
plt.figure(figsize=(7, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual Sales vs Predicted Sales")

plt.tight_layout()
plt.show()


# Step 12: Predict future sales using new advertising budget
new_data = pd.DataFrame({
    "TV": [200],
    "Radio": [40],
    "Newspaper": [30]
})

future_sales = model.predict(new_data)

print("\nFUTURE SALES PREDICTION")

print("TV Advertising:", 200)
print("Radio Advertising:", 40)
print("Newspaper Advertising:", 30)

print("Predicted Sales:", round(future_sales[0], 2))

print("\nPROJECT COMPLETED SUCCESSFULLY!")
