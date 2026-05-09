# =========================================================
# EMPLOYEE ATTRITION & PERFORMANCE ANALYSIS PROJECT
# =========================================================

# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# Optional styling
sns.set_style("whitegrid")

# =========================================================
# 2. LOAD DATASET
# =========================================================

folder_path = r"D:\New folder (2)"

file_path = r"D:\New folder (2)\Employee_Performance_and_Productivity_Data.csv"
df = pd.read_csv(file_path)

# =========================================================
# 3. BASIC DATA UNDERSTANDING
# =========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Unique values in each column
for col in df.columns:
    print(f"{col} : {df[col].nunique()}")


#print unique value count for that column
# print(df['Resigned'].value_counts())
# print(df['Monthly_Salary'].value_counts())
# print(df['Age'].value_counts())

# print(df['Hire_Date'].head(10))

# =========================================================
# 4. DATA CLEANING & PREPROCESSING
# =========================================================

# -----------------------------
# Convert Hire_Date to datetime
# -----------------------------


df['Hire_Date'] = pd.to_datetime(
    df['Hire_Date'],
    errors='coerce'
)
print(df['Hire_Date'].dtype)

# Create experience feature
df['Years_Since_Hire'] = (
    (pd.Timestamp.now() - df['Hire_Date']).dt.days // 365
)
print(df['Years_Since_Hire'].dtype)

# print(df.isnull().sum())

# -----------------------------
# Handle Missing Values
# -----------------------------

#now we are checking for any NA value in the integer or flow cols , fill with the median
#Why Median?
#Median is robust to outliers (better than mean in many cases)
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
# print(num_cols)

#similarly for string cols
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include='str').columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
print(cat_cols)

# =========================================================
# 5. LABEL ENCODING
# =========================================================

le = LabelEncoder()

for col in df.select_dtypes(include='str').columns:
    df[col] = le.fit_transform(df[col])

print("\nCategorical Encoding Completed")


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================
# 👉 Just observe:
# Extremely high/low salaries?
# Data entry errors?

#box plot
# sns.boxplot(x=df['Monthly_Salary'])
# plt.show()


#heat map
# This is a correlation heatmap—and it’s actually one of the most useful quick diagnostics in your entire project.

# What This Heatmap Shows
# 👉 It shows how strongly each column is related to every other column

# Values range from -1 to +1
# +1 (red) → strong positive relation
# -1 (blue) → strong negative relation
# 0 (grey) → no relation

# plt.figure(figsize=(12,8))
# sns.heatmap(df.corr(), cmap='coolwarm')
# plt.show()


# PHASE 3 - FEATURE ENGINEERING
# Goal: Turn raw HR data → meaningful signals for decision-making

# print(df.columns)

#Workload indicator
df['Effort_Score'] = (
    df['Work_Hours_Per_Week'] +
    df['Overtime_Hours'] +
    df['Projects_Handled'] * 2
)

#Performance Index (who perform better)
df['Performance_Index'] = (
    df['Performance_Score'] * 2 +
    df['Training_Hours'] * 0.5
)

#salary fairness (under paid or overpaid)
dept_avg_salary = df.groupby('Department')['Monthly_Salary'].transform('mean')
df['Salary_Gap'] = df['Monthly_Salary'] - dept_avg_salary

# print(df['Salary_Gap'])

#Worklife balance
df['Work_Life_Balance'] = (
    df['Work_Hours_Per_Week'] + df['Overtime_Hours']
)

#Promotion Score
df['Promotion_Score'] = (
    df['Performance_Score'] +
    df['Years_Since_Hire'] +
    df['Projects_Handled']
)

#Satisfaction Flag
df['Low_Satisfaction'] = df['Employee_Satisfaction_Score'] < 5

#High Effort but low pay
df['High_Effort_Low_Pay'] = (
    (df['Effort_Score'] > df['Effort_Score'].mean()) &
    (df['Salary_Gap'] < 0)
)


#PHASE 4 TURNING FEATURES TO BUSINESS INSIGHTS 

# Underpaid High Performers
#DF[BOOLEAN SEARIES] RETURNS ONLY THOSE VALUES WHICH ARE TRUE

underpaid_employees = df[
    (df['Performance_Score'] >= 4) &
    (df['Effort_Score'] > df['Effort_Score'].mean()) &
    (df['Salary_Gap'] < 0)
]

#UNDERPAID EMPLOYEES BECOMES A NEW DATA FRAME
underpaid_employees[
    ['Department', 'Monthly_Salary', 'Performance_Score', 'Salary_Gap']
].head()

# Promotion-Ready Employees
promotion_ready = df[
    (df['Promotion_Score'] > df['Promotion_Score'].mean()) &
    (df['Promotions'] == 0)
]

promotion_ready[
    ['Department', 'Performance_Score', 'Promotion_Score']
].head()

# Attrition Risk Employees (WHO IS LIKELY TO RESIGN)
attrition_risk = df[
    (df['Employee_Satisfaction_Score'] < 5) &
    (df['High_Effort_Low_Pay'] == True)
]

attrition_risk[
    ['Department', 'Employee_Satisfaction_Score', 'Salary_Gap']
].head() 

# Department-Level Problems
dept_workload = df.groupby('Department')[
    'Work_Life_Balance'
].mean().sort_values(ascending=False)


# =========================================================
# 8. EXPLORATORY DATA ANALYSIS
# =========================================================
#Visualization

# -------------------------------------------------
# Overtime vs Resignation
# -------------------------------------------------
# sns.boxplot(
#     x='Resigned',
#     y='Overtime_Hours',
#     data=df
# )
# plt.show()


# -------------------------------------------------
# Satisfaction vs Resignation
# -------------------------------------------------
# sns.boxplot(
#     x='Resigned',
#     y='Employee_Satisfaction_Score',
#     data=df
# )
# plt.show()


# -------------------------------------------------
# Department-wise Attrition
# -------------------------------------------------
# sns.countplot(
#     x='Department',
#     hue='Resigned',
#     data=df
# )
# plt.xticks(rotation=45)
# plt.show()

avg_salary = df.groupby('Years_Since_Hire')[
    'Monthly_Salary'
].mean()

# print(df['Years_Since_Hire'].value_counts().sort_index())
# avg_salary.plot(marker='o')

# plt.title("Average Salary by Experience")
# plt.xlabel("Years Since Hire")
# plt.ylabel("Average Salary")
# plt.show()

# sns.scatterplot(
#     x='Performance_Score',
#     y='Monthly_Salary',
#     data=df
# )

# plt.show()

# sns.scatterplot(
#     x='Training_Hours',
#     y='Performance_Score',
#     data=df
# )

# plt.show()

# sns.scatterplot(
#     x='Projects_Handled',
#     y='Employee_Satisfaction_Score',
#     data=df
# )

# plt.show()



#PHASE 5 MEACHINE LEARNING MODELING
""" First Decide: What Are You Predicting?

You have multiple possibilities:

Problem	Type
Predict resignation	- Classification
Predict salary - Regression
Predict promotion - Classification """

#Predicting resignation
y=df['Resigned']
X=df.drop(columns=['Resigned', 'Hire_Date']) #dropping resigned since that is something which we are trying to predict and hire date since we have created years since hire..and date doesnt work in ml model


#step 2 = train test split
# Training Data → model learns from this
# Testing Data → model is evaluated on this
""" We train on one part,
test on unseen data. """

X_train, X_test, y_train, y_test = train_test_split(
    X, #input features
    y, #target/op col
    test_size=0.2, 
    random_state=42
)

#model returns 4 things
""" x_train = model learn from this
x_test = model used this for prediction
y_train = correct answer for training
y_test = correct answer for testing (used to compare prediction) """


#SCALING
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#LOGISTIC REGRESSION
model = LogisticRegression(class_weight='balanced')

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

#EVALUATION
#ACCURACY
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

#CLASSIFICATION REPORT
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')

plt.xlabel("Predicted")
plt.ylabel("Actual")

# plt.show()

#PHASE 5D IMPROVING MODEL

# =========================================================
# 11. RANDOM FOREST MODEL
# =========================================================

# rf = RandomForestClassifier(
#     n_estimators=100,
#     random_state=42,
#     class_weight='balanced'
# )
# rf.fit(X_train, y_train)

# rf_pred = rf.predict(X_test)
# print(
#     "after random forest \n",classification_report(
#         y_test,
#         rf_pred
#     )
# )

#COMPARE ACCURACYprint(
# print(accuracy_score(y_test, rf_pred))


#PHASE 5E FEATURE IMPORTANCE
# “What factors most influence resignation?”
importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance.sort_values(
    ascending=False
).head(10)

importance.sort_values().tail(10).plot(
    kind='barh'
)

# plt.title("Top Features Influencing Resignation")

# plt.show()

# PHASE 6 - MODEL IMPROVEMENT
print(df['Resigned'].value_counts())