import joblib

# Trained model load karna
model = joblib.load("model.pkl")

print("===== Student Marks Prediction =====")

# User se input lena
study_hours = float(input("Study Hours: "))
attendance = float(input("Attendance (%): "))
previous_marks = float(input("Previous Marks: "))

# Prediction karna
prediction = model.predict([
    [study_hours, attendance, previous_marks]
])

# Result show karna
print("\nPredicted Final Marks:", round(prediction[0], 2))