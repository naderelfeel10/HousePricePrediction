import streamlit as st
import pandas as pd
from predict_module import predict_new_data  

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏠 House Price Prediction App")


uploaded_file = st.file_uploader("Upload CSV file with house features", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data")
    st.dataframe(df.head())

    if st.button("Predict Prices"):
        preds, submission = predict_new_data(df)
        st.subheader("Predicted Prices")
        st.dataframe(submission)
        # Download link
        csv = submission.to_csv(index=False)
        st.download_button("Download Predictions CSV", csv, "predictions.csv", "text/csv")