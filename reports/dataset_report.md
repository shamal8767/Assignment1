
# Dataset Understanding Report

## 1. Dataset Information

- Dataset: IBM HR Analytics Employee Attrition
- Total Records: 1470
- Total Columns: 35
- Target Variable: Attrition
- File Format: CSV

## 2. Target Variable

The target variable is Attrition.

- Yes: Employee left the organization.
- No: Employee stayed in the organization.

## 3. Target Distribution

- Employees who stayed: 1233
- Employees who left: 237
- Attrition Rate: 16.12%

## 4. Missing Values

Total missing values: 0

Age                         0
Attrition                   0
BusinessTravel              0
DailyRate                   0
Department                  0
DistanceFromHome            0
Education                   0
EducationField              0
EmployeeCount               0
EmployeeNumber              0
EnvironmentSatisfaction     0
Gender                      0
HourlyRate                  0
JobInvolvement              0
JobLevel                    0
JobRole                     0
JobSatisfaction             0
MaritalStatus               0
MonthlyIncome               0
MonthlyRate                 0
NumCompaniesWorked          0
Over18                      0
OverTime                    0
PercentSalaryHike           0
PerformanceRating           0
RelationshipSatisfaction    0
StandardHours               0
StockOptionLevel            0
TotalWorkingYears           0
TrainingTimesLastYear       0
WorkLifeBalance             0
YearsAtCompany              0
YearsInCurrentRole          0
YearsSinceLastPromotion     0
YearsWithCurrManager        0

## 5. Feature Types

- Numerical features: 26
- Categorical features: 9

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
