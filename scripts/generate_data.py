import pandas as pd
import numpy as np

def generate_hr_data(n=1000):
    np.random.seed(42)
    
    data = {
        'Age': np.random.randint(20, 60, n),
        'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n, p=[0.7, 0.2, 0.1]),
        'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n, p=[0.3, 0.65, 0.05]),
        'DistanceFromHome': np.random.randint(1, 30, n),
        'Education': np.random.randint(1, 6, n),
        'JobSatisfaction': np.random.randint(1, 5, n),
        'MonthlyIncome': np.random.randint(2000, 20000, n),
        'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7]),
        'TotalWorkingYears': np.random.randint(0, 40, n),
        'YearsAtCompany': np.random.randint(0, 20, n),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n),
        'WorkLifeBalance': np.random.randint(1, 5, n)
    }
    
    df = pd.DataFrame(data)
    
    # Logic to make attrition realistic
    # People with OverTime='Yes', low JobSatisfaction, and low MonthlyIncome are more likely to leave
    attrition_prob = 0.1
    attrition_prob += (df['OverTime'] == 'Yes').astype(float) * 0.2
    attrition_prob += (df['JobSatisfaction'] < 3).astype(float) * 0.15
    attrition_prob += (df['MonthlyIncome'] < 5000).astype(float) * 0.1
    attrition_prob += (df['DistanceFromHome'] > 20).astype(float) * 0.05
    
    # Normalize and clip probabilities
    attrition_prob = np.clip(attrition_prob, 0, 1)
    
    df['Attrition'] = np.random.binomial(1, attrition_prob)
    df['Attrition'] = df['Attrition'].map({1: 'Yes', 0: 'No'})
    
    return df

if __name__ == "__main__":
    df = generate_hr_data()
    df.to_csv('Analytics_Portfolio/Employee_Attrition_Predictor/data/hr_attrition.csv', index=False)
    print("Dataset generated successfully!")
