import joblib # to use the model1 and scaler
import pandas as pd # receving the data in a dataframe format
import streamlit as st # to create the web app
from pathlib import Path # to get the path of the model1 and scaler

BASE_DIR = Path(__file__).resolve().parent # get the path of the current directory

# download the model1 and scaler from the artifacts folder
model = joblib.load(BASE_DIR / 'artifacts/model.joblib') # load the model
scaler_data = joblib.load(BASE_DIR / 'artifacts/scaler.joblib') # load the scaler

scaler = scaler_data['scaler'] 
scale_cols = scaler_data['cols_to_scale']

 
# convert the categorical values to numerical values 
categories = {
    "Insurance_Plan"  :  {'Bronze':0, 'Silver':1, 'Gold':2},
    "Region"  :  {'Northwest':1, 'Southeast':2, 'Northeast':0, 'Southwest':3},
    "BMI_Category"  :  {'Normal':0, 'Obesity':1, 'Overweight':2, 'Underweight':3},
    "Medical History" : {
                'Diabetes' : 6,
                'High blood pressure' : 6,
                'Heart disease' : 8,
                'Thyroid' : 5,
                'No Disease' : 0,
                'Diabetes & High blood pressure' : 12,
                'High blood pressure & Heart disease' : 14,
                'Diabetes & Heart disease' : 14,
                'Diabetes & Thyroid' : 11
                },
    "Gender" : {'Male':1, 'Female':0},
    "Smoking_Status" : {'No Smoking' :(0,0), 'Regular' :(0,1), 'Occasional' :(1,0)},
    "Employment_Status" : {'Salaried':(1,0), 'Self-Employed':(0,1), 'Freelancer':(0,0)}
    
    }


# Input -> convert category to numeric -> scale the values -> predict the output

st.title ("Premium prediction for Life Insurance")

# receive the user data
with st.form("input"):
    age = st.number_input("Age", min_value=18, max_value=100, value=20)
    region = st.selectbox("Region", categories["Region"])
    dependents = st.number_input("Number of Dependants", min_value=0, max_value=5, value=0)
    bmi = st.selectbox("BMI Category", categories["BMI_Category"])
    income = st.number_input("Income in Lakhs", min_value=0, max_value=100, value=10)
    history = st.selectbox("Medical History", categories["Medical History"])
    plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
    gender = st.selectbox("Gender", categories["Gender"])
    smoking = st.selectbox("Smoking Status", categories["Smoking_Status"])
    employment = st.selectbox("Employment Status", categories["Employment_Status"])

    # submit button
    submitted = st.form_submit_button("Submit the details")

# convert the user input  into a dataframe format such a way that your ml model can understand it
if submitted:
    data_df = pd.DataFrame([{
        "Age": age,
        "Region" : categories["Region"][region],
        "Number Of Dependants" : dependents,
        "BMI_Category" : categories["BMI_Category"][bmi],
        "Income_Lakhs" : income,
        "Medical History" : categories["Medical History"][history],
        "Insurance_Plan" : categories["Insurance_Plan"][plan],
        "Gender_Male" : categories["Gender"][gender],
        "Smoking_Status_Occasional" : categories["Smoking_Status"][smoking][0],
        "Smoking_Status_Regular" : categories["Smoking_Status"][smoking][1],
        "Employment_Status_Salaried" : categories["Employment_Status"][employment][0],
        "Employment_Status_Self-Employed" : categories["Employment_Status"][employment][1]


    }])

    data_df[scale_cols] = scaler.transform(data_df[scale_cols])
    predited_premium = model.predict(data_df)
    st.success(f"Premium need to pay : {predited_premium}")