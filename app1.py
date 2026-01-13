import streamlit as st
import joblib
import matplotlib.pyplot as plt

# Load model and vectorizer
model = joblib.load("recruitment_scam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("🚨Recruitment Scam Detection")

text = st.text_area("Enter job description")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter text")
    else:
        # Transform the text
        X = vectorizer.transform([text])

        # Get probabilities
        proba = model.predict_proba(X)[0]
        scam_prob = proba[1] * 100
        legit_prob = proba[0] * 100

        # Display probabilities
        st.write(f"Scam Probability: {scam_prob:.2f}%")
        st.write(f"Legitimate Probability: {legit_prob:.2f}%")

        # Display result
        if scam_prob > 40:
            st.error("🚨 Scam Job Posting")
        else:
            st.success("✅ Legitimate Job Posting")

        # Pie chart visualization
        fig, ax = plt.subplots()
        ax.pie([scam_prob, legit_prob], labels=["Scam", "Legitimate"],
               colors=["red", "green"], autopct="%1.1f%%", startangle=90)
        ax.axis("equal")  # Equal aspect ratio ensures pie chart is circular
        st.pyplot(fig)
