
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create a dataset
data = {
    "Student": ["Aryan", "Rahul", "Priya", "Amit", "Sneha",
                "Rohit", "Neha", "Karan"],
    "Python": [85, 70, 92, 65, 88, 75, 95, 60],
    "SQL": [80, 75, 90, 70, 85, 65, 92, 55],
    "Statistics": [75, 68, 95, 60, 80, 72, 90, 58]
}

df = pd.DataFrame(data)

# Step 2: Display dataset
print("STUDENT DATA:")
print(df)

# Step 3: Calculate average marks
df["Average"] = df[["Python", "SQL", "Statistics"]].mean(axis=1)

# Step 4: Find highest scorer
topper = df.loc[df["Average"].idxmax()]

print("\nTOPPER:")
print(topper)

# Step 5: Calculate subject averages
print("\nSUBJECT AVERAGES:")
print(df[["Python", "SQL", "Statistics"]].mean())

# Step 6: Add result column
df["Result"] = np.where(df["Average"] >= 60, "Pass", "Fail")

print("\nFINAL RESULTS:")
print(df)

# Step 7: Visualize student performance
plt.figure(figsize=(10, 5))

plt.bar(df["Student"], df["Average"])

plt.title("Student Performance Analysis")
plt.xlabel("Students")
plt.ylabel("Average Marks")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Step 8: Save analyzed data
df.to_csv("student_analysis.csv", index=False)

print("\nAnalysis completed successfully!")
print("File saved as student_analysis.csv")
