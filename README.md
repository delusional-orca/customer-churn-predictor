# Customer Churn Predictor

Predicts which telecom customers are likely to leave, using the
Kaggle Telco Customer Churn dataset (7,043 customers, 26.5% churn).

## Approach
- Cleaned the data and explored churn patterns
- Compared Logistic Regression, Random Forest and XGBoost (5-fold CV)
- Chose Logistic Regression: similar AUC, easier to explain
- Set a 0.60 cutoff using assumed offer cost and customer value
- Built a Streamlit app

## Test results
AUC 0.84, recall 71%, precision 54%

## Insights
Churn is higher for month-to-month, fiber optic, electronic check
and newer customers.

![Churn drivers](churn_drivers.png)

## Run it
    pip install -r requirements.txt
    streamlit run app.py


## App preview
### High-risk customer
![High-risk customer](high_risk.png)

### Low-risk customer
![Low-risk customer](low_risk.png)
