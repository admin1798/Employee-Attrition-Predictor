# Employee Attrition Predictor: HR Analytics for Business Decision Making

## 📊 Executive Summary
This project addresses the high cost of employee turnover by using Machine Learning to predict which employees are likely to leave. By identifying key "churn" drivers, HR departments can take proactive measures to improve retention and save recruitment costs.

## 🛠️ Tech Stack
- **Language:** Python 3.13
- **Libraries:** Pandas, Scikit-Learn, NumPy, Matplotlib, Seaborn
- **Model:** Random Forest Classifier

## 📈 Key Insights
Based on the analysis of 1,000 employee records:
1.  **Top Attrition Drivers:** Monthly Income, Total Working Years, and Distance from Home.
2.  **Income Sensitivity:** Employees below a certain income threshold are 3x more likely to leave.
3.  **Burnout Indicators:** Overtime is a significant qualitative factor in attrition.

## 💡 Business Recommendations
- **Compensation Review:** Conduct a market salary benchmark for high-risk departments.
- **Remote Work Policy:** Since 'Distance from Home' is a key driver, implementing hybrid/remote work could significantly reduce churn.
- **Career Pathing:** Employees with 3-5 years of tenure (TotalWorkingYears) show higher exit rates; targeted retention programs should focus on this "mid-career" segment.

## 📂 Project Structure
- `data/`: Contains the HR dataset and results.
- `scripts/`: Python scripts for data generation and analysis.
- `README.md`: Business context and results summary.
