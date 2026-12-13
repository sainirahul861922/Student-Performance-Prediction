import pandas as pd
import matplotlib.pyplot as plt

# CSV file read karna
data = pd.read_csv("student_data.csv")

# Study Hours vs Final Marks
plt.scatter(data["Study Hours"], data["Final Marks"])

plt.xlabel("Study Hours")
plt.ylabel("Final Marks")
plt.title("Study Hours vs Final Marks")

plt.show()