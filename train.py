import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. CSV file read karna
data = pd.read_csv("student_data.csv")

print("Dataset:")
print(data)

# 2. Features aur Target
X = data[["Study Hours", "Attendance", "Previous Marks"]]
y = data["Final Marks"]

# 3. Training aur Testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ML Model banana
model = LinearRegression()

# 5. Model ko train karna
model.fit(X_train, y_train)

# 6. Prediction
prediction = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(prediction)

# 7. Model ki performance
mae = mean_absolute_error(y_test, prediction)
r2 = r2_score(y_test, prediction)

print("\nMean Absolute Error:", mae)
print("R2 Score:", r2)

# 8. Trained model save karna
joblib.dump(model, "model.pkl")

print("\nModel successfully save ho gaya!")