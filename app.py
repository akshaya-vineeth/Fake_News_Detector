import streamlit as st
import pickle


with open("tfidvector.pkl", "rb") as f:
    tf = pickle.load(f)

with open("logistic.pkl", "rb") as f:
    lr = pickle.load(f)

st.title("Fake News Detector")

news_text = st.text_area("Enter News Article")

if st.button("Check News"):

    if news_text.strip() == "":
        st.warning("Please enter text")

    else:
        
        text_vector = tf.transform([news_text])

        
        prediction = lr.predict(text_vector)[0]

        
        probability = lr.predict_proba(text_vector).max()

        if prediction == [0]:
            st.error(f"Fake News")
        else:
            st.success(f"Real News")