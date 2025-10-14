# app.py (Aesthetic Version)
import streamlit as st
import pickle
import numpy as np
import requests
import plotly.express as px

# ------------------ Load Depression Model ------------------
with open('models/depression_model.pkl', 'rb') as f:
    model = pickle.load(f)

# ------------------ App Title ------------------
st.set_page_config(page_title="Student Depression Predictor", layout="wide")
st.markdown("<h1 style='color:#4B0082;'>🎓 Student Depression Predictor</h1>", unsafe_allow_html=True)
st.write("""
Welcome! Fill in the student details below to see if they are at risk of depression.
""")

# ------------------ Input Sections ------------------
with st.expander("👤 Personal Info"):
    gender = st.selectbox('Gender', ['Male', 'Female'])
    cgpa = st.slider('CGPA (0-10)', 0.0, 10.0, step=0.1)
    family_history = st.selectbox('Family History of Mental Illness', ['Yes', 'No'])

with st.expander("📚 Academic & Work Pressure"):
    col1, col2 = st.columns(2)
    with col1:
        academic_pressure = st.slider('Academic Pressure (0-10)', 0, 10)
        work_study_hours = st.slider('Work/Study Hours per day', 0, 20)
    with col2:
        work_pressure = st.slider('Work Pressure (0-10)', 0, 10)
        job_satisfaction = st.slider('Job Satisfaction (0-10)', 0, 10)

with st.expander("🛌 Lifestyle & Mental Health"):
    sleep_duration = st.selectbox('Sleep Duration', ['<5h', '5-6h', '6-7h', '7-8h', '>8h'])
    suicidal_thoughts = st.selectbox('Have you had suicidal thoughts?', ['Yes', 'No'])
    financial_stress = st.selectbox('Financial Stress', ['Yes', 'No'])

# ------------------ Preprocess Inputs ------------------
def preprocess_inputs():
    sleep_mapping = {'<5h':0,'5-6h':1,'6-7h':2,'7-8h':3,'>8h':4}
    return np.array([[
        1 if gender=='Male' else 0,
        academic_pressure,
        work_pressure,
        cgpa,
        job_satisfaction,
        sleep_mapping[sleep_duration],
        1 if suicidal_thoughts=='Yes' else 0,
        work_study_hours,
        1 if financial_stress=='Yes' else 0,
        1 if family_history=='Yes' else 0
    ]]).reshape(1,-1)

# ------------------ Predict Button ------------------
if st.button('🧠 Predict Depression Risk'):
    input_data = preprocess_inputs()
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error('⚠️ The student may be at risk of depression.')
    else:
        st.success('✅ The student is unlikely to be at risk of depression.')

    # Optional: show bar chart of input metrics
    metrics = {
        "Academic Pressure": academic_pressure,
        "Work Pressure": work_pressure,
        "CGPA": cgpa,
        "Job Satisfaction": job_satisfaction,
        "Work/Study Hours": work_study_hours
    }
    fig = px.bar(x=list(metrics.keys()), y=list(metrics.values()), color=list(metrics.values()),
                 color_continuous_scale='Viridis', title="Input Metrics Overview")
    st.plotly_chart(fig, use_container_width=True)

# ------------------ Mental Health Chatbot (Groq) ------------------
st.header("SAATHI - Your companion in need")
st.write("⚠️ This chatbot is educational only and not a substitute for professional help.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for role, content in st.session_state.chat_history:
    if role=="user":
        st.markdown(f"**You:** {content}")
    else:
        st.markdown(f"**Bot:** {content}")

user_input = st.text_input("Ask anything about mental health:")

if st.button("Ask Chatbot"):
    if user_input.strip():
        try:
            st.session_state.chat_history.append(("user", user_input))
            headers = {"Authorization": f"Bearer {"Enter your key"}", "Content-Type":"application/json"}
            messages = [{"role": "system", "content": "You are a kind mental health assistant. Be empathetic. Do not give medical diagnoses."}]
            for role, content in st.session_state.chat_history:
                messages.append({"role": role, "content": content})
            data = {"model":"openai/gpt-oss-20b", "messages": messages}
            response = requests.post("https://api.groq.com/openai/v1/chat/completions"  , headers=headers, json=data)
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            st.session_state.chat_history.append(("assistant", answer))
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please enter a question before clicking the button.")
