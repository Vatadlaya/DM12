import pandas as pd 

df = pd.read_csv('Diabetes_data.csv')

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

st.title("Diabetes Prediction Application")
st.write(
    "This application uses a **Decision Tree Classification Model** "
    "to predict whether a patient is **Diabetic or Not Diabetic** "
    "based on medical input parameters."
)

X = df.drop("class", axis=1)   # Features
y = df["class"]               # Target (0 = Not Diabetic, 1 = Diabetic)
 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


model = DecisionTreeClassifier(random_state=477)
model.fit(X_train, y_train)

st.subheader("Enter Patient Details")
 
# Accepting input from the user using streamlit widgets
import streamlit as st

age = st.number_input("Age:", min_value = 10, max_value = 120, value = 60)
gender = st.selectbox(
    "You are a female:",
    ("Yes", "No")
)

polydipsia = st.selectbox(
    "Drinking lot of water:",
    ("Yes", "No")
)
polyphagia = st.selectbox(
    "Eating a lot:",
    ("Yes", "No")
)
polyuria = st.selectbox(
    "Passing lot of urine:",
    ("Yes", "No")
)
alopecia = st.selectbox(
    "Experience loss of hair:",
    ("Yes", "No")
)
weight_loss = st.selectbox(
    "Sudden loss of weight:",
    ("Yes", "No")
)
fatigability = st.selectbox(
    "Easily get tired:",
    ("Yes", "No")
)
genital_thrush = st.selectbox(
    "Have genital thrush(e.g vaginal thrush):",
    ("Yes", "No")
)
vision_blurring = st.selectbox(
    "Have loss of vision:",
    ("Yes", "No")
)
pruritis = st.selectbox(
    "Have itching of body:",
    ("Yes", "No")
)
irritability = st.selectbox(
    "Get easily angry or emotional:",
    ("Yes", "No")
)
wound_healing = st.selectbox(
    "Do your wounds take long to heal?",
    ("Yes", "No")
)
muscle_stiffness = st.selectbox(
    "Body muscles are stiff:",
    ("Yes", "No")
)
obesity = st.selectbox(
    "Your BMI is 30 or above. To calculate BMI, click here:",
    ("Yes", "No")
)

df['polydipsia'] = df['polydipsia'].map({'Yes': 1, 'No': 0})

df['polyphagia'] = df['polyphagia'].map({'Yes': 1, 'No': 0})

df['polyuria'] = df['polyuria'].map({'Yes': 1, 'No': 0})

df['alopecia'] = df['alopecia'].map({'Yes': 1, 'No': 0})

df['weight_loss'] = df['weight_loss'].map({'Yes': 1, 'No': 0})

df['fatigability'] = df['fatigability'].map({'Yes': 1, 'No': 0})

df['genital_thrush'] = df['genital_thrush'].map({'Yes': 1, 'No': 0})

df['vision_blurring'] = df['vision_blurring'].map({'Yes': 1, 'No': 0})

df['pruritis'] = df['pruritis'].map({'Yes': 1, 'No': 0})

df['irritability'] = df['irritability'].map({'Yes': 1, 'No': 0})

df['wound_healing'] = df['wound_healing'].map({'Yes': 1, 'No': 0})

df['muscle_stiffness'] = df['muscle_stiffnes'].map({'Yes': 1, 'No': 0})

df['obesity'] = df['obesity'].map({'Yes': 1, 'No': 0})

# on as we click the button the input data gets stored as an array  
if st.button("Predict Diabetes"):
 
    input_data = np.array([[
        age,
        gender,
        polydipsia,
        polyphagia,
        polyuria,
        alopecia,
        weight_loss,
        fatigability,
        genital_thrush,
        vision_blurring,
        pruritis,
        irritability,
        wound_healing,
        muscle_stiffness,
        obesity
    ]])


    input_scaled = scaler.transform(input_data)
 
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][prediction]
 
    if prediction == 1:
        st.error(f"Prediction: **Diabetic** ({probability:.2f} confidence)")
    else:
        st.success(f"Prediction: **Not Diabetic** ({probability:.2f} confidence)")
        