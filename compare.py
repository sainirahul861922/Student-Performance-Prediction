import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Dataset load
data = pd.read_csv("student_data.csv")

# Trained model load
model = joblib.load("model.pkl")

# Features
X = data[["Study Hours", "Attendance", "Previous Marks"]]

# Actual marks
actual_marks = data["Final Marks"]

# Prediction
predicted_marks = model.predict(X)

# Print comparison
print("Actual Marks vs Predicted Marks")

for actual, predicted in zip(actual_marks, predicted_marks):
    print("Actual:", actual, "Predicted:", round(predicted, 2))

# Graph
plt.scatter(actual_marks, predicted_marks)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual Marks vs Predicted Marks")

plt.show()