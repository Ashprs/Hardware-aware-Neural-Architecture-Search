import streamlit as st
import numpy as np
import pandas as pd
import sys
import os
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend import cuckoo_search_dynamic, build_and_evaluate_model, X, y

st.set_page_config(page_title="CKD Hardware-Aware NAS Predictor", layout="centered")

st.title("Chronic Kidney Disease Prediction")
st.markdown("<h4>Hardware-Aware Neural Architecture Search (NAS) Model</h4>", unsafe_allow_html=True)

# Center align all elements
st.markdown("""
<style>
    .css-1d391kg, .css-1d391kg > div, .css-1d391kg > div > div { display: flex; justify-content: center; align-items: center; }
    .css-18ni7ap { text-align: center; }
</style>
""", unsafe_allow_html=True)


# Train model only once at app launch
if 'trained' not in st.session_state:
    with st.spinner('Model is training... Please wait.'):
        optimal_nest = cuckoo_search_dynamic(num_nests=5, num_iterations=3)
        model, latency, memory, energy, accuracy = build_and_evaluate_model(optimal_nest, X, y)
        st.session_state['trained'] = True
        st.session_state['optimal_nest'] = optimal_nest
        st.session_state['model'] = model
        st.session_state['latency'] = latency
        st.session_state['memory'] = memory
        st.session_state['energy'] = energy
        st.session_state['accuracy'] = accuracy
    st.success('Model is ready! Enter patient data below:')
else:
    optimal_nest = st.session_state['optimal_nest']
    model = st.session_state['model']
    latency = st.session_state['latency']
    memory = st.session_state['memory']
    energy = st.session_state['energy']
    accuracy = st.session_state['accuracy']
    st.success('Model is ready! Enter patient data below:')
input_features = list(X.columns)
user_input = {}
st.markdown("<b>Enter Patient Data:</b>", unsafe_allow_html=True)

# Define feature types for placeholder
feature_types = {}
for col in X.select_dtypes(include=[np.number]).columns:
    feature_types[col] = 'float' if X[col].dtype == float else 'int'
for col in X.select_dtypes(exclude=[np.number]).columns:
    feature_types[col] = 'text'

# Arrange input fields 4 per row
rows = [input_features[i:i+4] for i in range(0, len(input_features), 4)]
for row in rows:
    cols = st.columns(len(row))
    for idx, feature in enumerate(row):
        user_input[feature] = cols[idx].text_input(
            feature,
            placeholder=f"Enter {feature_types[feature]} value",
            key=feature
        )

if st.button("Predict CKD"):
    input_df = pd.DataFrame([user_input])
    for col in X.select_dtypes(include=[np.number]).columns:
        input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
    input_df[X.select_dtypes(include=[np.number]).columns] = input_df[X.select_dtypes(include=[np.number]).columns].fillna(X.median())
    input_df[X.select_dtypes(exclude=[np.number]).columns] = input_df[X.select_dtypes(exclude=[np.number]).columns].fillna(X.mode().iloc[0])
    for col in ['pc', 'htn', 'dm', 'cad', 'pe', 'ane']:
        input_df[col] = label_encoder.fit_transform(input_df[col])
    X_selected = input_df.iloc[:, optimal_nest['features']]
    pred = model.predict(X_selected)
    result_class = "Chronic Kidney Disease" if pred[0][0] < 0.5 else "Not Chronic Kidney Disease"
    st.markdown(f"<h3>Prediction Result: <span style='color:blue'>{result_class}</span></h3>", unsafe_allow_html=True)
    st.markdown(f"<b>Model Specs:</b>", unsafe_allow_html=True)
    st.markdown(f"Accuracy: <b>{accuracy:.2f}</b>", unsafe_allow_html=True)
    st.markdown(f"Latency: <b>{latency:.4f} sec</b>", unsafe_allow_html=True)
    st.markdown(f"Memory Used: <b>{memory:.2f} MB</b>", unsafe_allow_html=True)
    st.markdown(f"Energy Consumption: <b>{energy:.2f}</b>", unsafe_allow_html=True)
