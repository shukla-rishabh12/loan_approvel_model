from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
app= Flask(__name__)
# load model
model=pickle.load(open("final_pipeline.pkl","rb"))
@app.route("/")
def home():
    return render_template ("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    age = int( request.form["age"] )
    # obj
    occupation_status=request.form["occupation_status"]

    years_employed=float(request.form['years_employed'])
    annual_income=int(request.form['annual_income'])
    credit_score=int(request.form['credit_score'])
    credit_history_years=float(request.form['credit_history_years'])
    savings_assets=int(request.form['savings_assets'])
    current_debt=int(request.form['current_debt'])
    # 0/1
    defaults_on_file=request.form['defaults_on_file']
    delinquencies_last_2yrs=request.form['delinquencies_last_2yrs']
    derogatory_marks=request.form['derogatory_marks']
    # obj
    product_type=request.form['product_type']
    loan_intent=request.form['loan_intent']

    loan_amount=int(request.form['loan_amount'])
    interest_rate=float(request.form['interest_rate'])
    debt_to_income_ratio=float(request.form['debt_to_income_ratio'])
    loan_to_income_ratio=float(request.form['loan_to_income_ratio'])
    payment_to_income_ratio  =float(request.form['payment_to_income_ratio'])






    input_dict = {
    'age': [age],
    'occupation_status': [occupation_status],
    'years_employed': [years_employed],
    'annual_income': [annual_income],
    'credit_score': [credit_score],
    'credit_history_years': [credit_history_years],
    'savings_assets': [savings_assets],
    'current_debt': [current_debt],
    'defaults_on_file': [defaults_on_file],
    'delinquencies_last_2yrs': [delinquencies_last_2yrs],
    'derogatory_marks': [derogatory_marks],
    'product_type': [product_type],
    'loan_intent': [loan_intent],
    'loan_amount': [loan_amount],
    'interest_rate': [interest_rate],
    'debt_to_income_ratio': [debt_to_income_ratio],
    'loan_to_income_ratio': [loan_to_income_ratio],
    'payment_to_income_ratio': [payment_to_income_ratio]
}







# Create DataFrame for single prediction







    input_data= pd.DataFrame(input_dict)
    categorical_columns = ['occupation_status', 'product_type', 'loan_intent']
    for col in categorical_columns:
        input_data[col] = input_data[col].astype(str)
    


    pred=model.predict(input_data)[0]
    
    if pred==0:
        result="Not Approved"
    else:
        result="Approved"  

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)

