import streamlit as st
import joblib
import pandas as pd 

# load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("📝 Sentiment Classifier")
st.write("Paste a review below, and I'll predict its sentiment!")

user_input = st.text_area("Enter your review:", height = 200)

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some review text.")
    else:
        vec_input = vectorizer.transform([user_input])
        prediction = model.predict(vec_input)[0]
        st.success(f"Predicted Sentiment: **{prediction}** 🎉")