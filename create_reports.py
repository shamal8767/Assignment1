import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create output folders
os.makedirs("reports", exist_ok=True)
os.makedirs("images", exist_ok=True)

# Load dataset
df = pd.read_csv("data/HR-Employee-Attrition.csv")

# -----------------------------
# 1. BUSINESS PROBLEM STATEMENT
# -----------------------------

business_problem = """
# Business Problem Statement
## Project: Employee Attrition Prediction

### 1. Introduction
Employee attrition occurs when employees leave an organization voluntarily
or involuntarily. High employee attrition can affect business performance,
productivity, recruitment costs and employee morale.

### 2. Business Problem
Organizations face challenges in identifying employees who are likely
to leave. This project aims to use HR analytics and machine learning
to identify patterns associated with employee attrition.

### 3. Project Objective
To develop a machine learning system that predicts whether an employee
is likely to leave the organization based on available HR information.

### 4. Business Stakeholders
- HR Managers: Monitor employee turnover and retention.
- Business Managers: Maintain team productivity.
- Employees: Benefit from improved workplace policies.
- Senior Management: Make strategic workforce decisions.
- Recruitment Teams: Plan future hiring requirements.

### 5. Business Impact
- Increased recruitment and training expenses.
- Loss of experienced employees.
- Reduced productivity.
- Increased workload for remaining employees.
- Possible decline in employee morale.

### 6. Employee Retention Strategies
- Competitive compensation and benefits.
- Career growth and promotion opportunities.
- Employee engagement programs.
- Work-life balance.
- Regular feedback and performance reviews.

### 7. Expected Outcome
A predictive model that helps HR teams identify potential attrition
risks and develop appropriate employee retention strategies.

The model will support HR decisions, not replace human judgment.
"""

with open("reports/business_problem.md", "w", encoding="utf-8") as f:
    f.write(business_problem)

# -----------------------------
# 2. FEATURE DICTIONARY
# -----------------------------

descriptions = {
    "Age": "Employee's age in years",
    "Attrition": "Whether the employee left the organization (Target)",
    "BusinessTravel": "Frequency of business travel",
    "DailyRate": "Daily pay rate",
    "Department": "Employee's department",
    "DistanceFromHome": "Distance between home and workplace",
    "Education": "Education level (1 to 5)",
    "EducationField": "Employee's field of education",
    "EmployeeCount": "Employee count field",
    "EmployeeNumber": "Unique employee identification number",
    "EnvironmentSatisfaction": "Satisfaction with work environment (1 to 4)",
    "Gender": "Employee's gender category",
    "HourlyRate": "Hourly pay rate",
    "JobInvolvement": "Level of job involvement (1 to 4)",
    "JobLevel": "Employee's job level",
    "JobRole": "Employee's job role",
    "JobSatisfaction": "Job satisfaction rating (1 to 4)",
    "MaritalStatus": "Employee's marital status",
    "MonthlyIncome": "Monthly salary",
    "MonthlyRate": "Monthly rate",
    "NumCompaniesWorked": "Number of companies previously worked for",
    "Over18": "Whether employee is over 18",
    "OverTime": "Whether employee works overtime",
    "PercentSalaryHike": "Percentage salary increase",
    "PerformanceRating": "Employee performance rating",
    "RelationshipSatisfaction": "Relationship satisfaction rating (1 to 4)",
    "StandardHours": "Standard working hours field",
    "StockOptionLevel": "Stock option level (0 to 3)",
    "TotalWorkingYears": "Total years of professional experience",
    "TrainingTimesLastYear": "Training sessions attended last year",
    "WorkLifeBalance": "Work-life balance rating (1 to 4)",
    "YearsAtCompany": "Years spent at current company",
    "YearsInCurrentRole": "Years in current job role",
    "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years working with current manager"
}

feature_dictionary = pd.DataFrame({
    "Feature": df.columns,
    "Description": [descriptions.get(col, "HR dataset feature") for col in df.columns],
    "Data_Type": [str(df[col].dtype) for col in df.columns],
    "Feature_Type": [
        "Target Variable" if col == "Attrition"
        else "Categorical" if df[col].dtype == "object"
        else "Numerical"
        for col in df.columns
    ],
    "Unique_Values": [df[col].nunique() for col in df.columns],
    "Missing_Values": [df[col].isnull().sum() for col in df.columns]
})

feature_dictionary.to_csv(
    "reports/feature_dictionary.csv", index=False
)

# -----------------------------
# 3. DATASET REPORT
# -----------------------------

missing = df.isnull().sum()
attrition = df["Attrition"].value_counts()
attrition_rate = df["Attrition"].eq("Yes").mean() * 100

dataset_report = f"""
# Dataset Understanding Report

## 1. Dataset Information

- Dataset: IBM HR Analytics Employee Attrition
- Total Records: {df.shape[0]}
- Total Columns: {df.shape[1]}
- Target Variable: Attrition
- File Format: CSV

## 2. Target Variable

The target variable is Attrition.

- Yes: Employee left the organization.
- No: Employee stayed in the organization.

## 3. Target Distribution

- Employees who stayed: {attrition.get('No', 0)}
- Employees who left: {attrition.get('Yes', 0)}
- Attrition Rate: {attrition_rate:.2f}%

## 4. Missing Values

Total missing values: {missing.sum()}

{missing.to_string()}

## 5. Feature Types

- Numerical features: {len(df.select_dtypes(include="number").columns)}
- Categorical features: {len(df.select_dtypes(include="object").columns)}

## 6. Dataset Quality

The dataset contains employee-related information such as age,
department, job role, salary, satisfaction, experience and work-life
balance.

Missing values and duplicate records will be checked during
data preprocessing.

## 7. Initial Observation

The target classes are imbalanced because the number of employees
who stayed is greater than the number who left.

This imbalance must be considered during model evaluation.
"""

with open("reports/dataset_report.md", "w", encoding="utf-8") as f:
    f.write(dataset_report)

# -----------------------------
# 4. BASIC EDA CHARTS
# -----------------------------

sns.set_theme(style="whitegrid")

# Attrition distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Attrition")
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("images/attrition_distribution.png", dpi=150)
plt.close()

# Numerical feature distributions
numeric_cols = df.select_dtypes(include="number").columns.tolist()
numeric_cols = [col for col in numeric_cols if df[col].nunique() > 1]

df[numeric_cols].hist(figsize=(18, 16), bins=20)
plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()
plt.savefig("images/numeric_distributions.png", dpi=150)
plt.close()

# Correlation matrix
plt.figure(figsize=(18, 14))
correlation = df.select_dtypes(include="number").corr()
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("images/correlation_matrix.png", dpi=150)
plt.close()

# -----------------------------
# 5. WORKFLOW DIAGRAM
# -----------------------------


# -----------------------------
# 4. WORKFLOW DIAGRAM
# -----------------------------

workflow = """
# Employee Attrition Prediction – Project Workflow

```mermaid
flowchart TD
    A[Business Understanding] --> B[Dataset Collection]
    B --> C[Dataset Understanding]
    C --> D[Exploratory Data Analysis]
    D --> E[Data Cleaning]
    E --> F[Feature Engineering]
    F --> G[Train Test Split]
    G --> H[Model Training]
    H --> I[Model Evaluation]
    I --> J[Model Comparison]
    J --> K[Final Prediction]
    K --> L[Business Recommendations]
```

## Workflow Explanation

1. Understand the employee attrition business problem.
2. Collect the HR analytics dataset.
3. Understand columns and identify the target.
4. Perform exploratory data analysis.
5. Handle missing values and duplicates.
6. Prepare features for machine learning.
7. Divide data into training and testing sets.
8. Train classification algorithms.
9. Evaluate model performance.
10. Compare models and prepare recommendations.
"""

with open("reports/workflow.md", "w", encoding="utf-8") as f:
    f.write(workflow)
