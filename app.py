import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Rossmann Sales Forecast", page_icon="Sales", layout="wide")
st.title("Rossmann Pharmaceuticals - Sales Forecasting App")

@st.cache_resource
def load_model():
    pkl_files = [f for f in os.listdir('.') if f.endswith('.pkl')]
    if not pkl_files:
        return None
    latest_model = sorted(pkl_files)[-1]
    with open(latest_model, 'rb') as f:
        model = pickle.load(f)
    return model

model = load_model()

if model is None:
    st.error("No trained .pkl model found in directory! Pehle model save karein.")
else:
    st.sidebar.success("Model Loaded Successfully!")
    mode = st.sidebar.radio("Select Prediction Mode", ["Single Store Input", "CSV Batch Upload"])
    
    if mode == "Single Store Input":
        st.subheader("Single Store Prediction Input")
        col1, col2 = st.columns(2)
        
        with col1:
            store = st.number_input("Store ID", min_value=1, max_value=1115, value=1)
            day_of_week = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(7)))
            promo = st.selectbox("Promo Active?", [0, 1])
            school_holiday = st.selectbox("School Holiday?", [0, 1])
            
        with col2:
            comp_dist = st.number_input("Competition Distance (m)", value=1000)
            state_holiday = st.selectbox("State Holiday", ["0", "a", "b", "c"])
            store_type = st.selectbox("Store Type", ["a", "b", "c", "d"])
            assortment = st.selectbox("Assortment Level", ["a", "b", "c"])
            
        if st.button("Predict Sales"):
            input_df = pd.DataFrame([{
                'Store': store, 'DayOfWeek': day_of_week, 'Promo': promo,
                'SchoolHoliday': school_holiday, 'CompetitionDistance': comp_dist,
                'Year': 2026, 'Month': 8, 'Day': 14, 'WeekOfYear': 33,
                'IsWeekend': 1 if day_of_week >= 5 else 0, 'IsMonthStart': 0,
                'IsMonthEnd': 0, 'IsMonthMid': 1, 'StateHoliday': state_holiday,
                'StoreType': store_type, 'Assortment': assortment
            }])
            pred = model.predict(input_df)[0]
            st.success(f"Predicted Sales: ${pred:,.2f}")

    elif mode == "CSV Batch Upload":
        st.subheader("Batch Prediction via CSV Upload")
        uploaded_file = st.file_uploader("Upload Test CSV", type=["csv"])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file, parse_dates=['Date'])
            df['Year'] = df['Date'].dt.year
            df['Month'] = df['Date'].dt.month
            df['Day'] = df['Date'].dt.day
            df['DayOfWeek'] = df['Date'].dt.dayofweek
            df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
            df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
            df['IsMonthStart'] = df['Date'].dt.is_month_start.astype(int)
            df['IsMonthEnd'] = df['Date'].dt.is_month_end.astype(int)
            df['IsMonthMid'] = df['Day'].apply(lambda x: 1 if (10 <= x <= 20) else 0)
            
            df['CompetitionDistance'] = df['CompetitionDistance'].fillna(1000)
            df['StateHoliday'] = df['StateHoliday'].astype(str)
            df['StoreType'] = df['StoreType'].astype(str)
            df['Assortment'] = df['Assortment'].astype(str)
            
            features = ['Store', 'DayOfWeek', 'Promo', 'SchoolHoliday', 'CompetitionDistance', 
                        'Year', 'Month', 'Day', 'WeekOfYear', 'IsWeekend', 
                        'IsMonthStart', 'IsMonthEnd', 'IsMonthMid', 'StateHoliday', 'StoreType', 'Assortment']
            
            if st.button("Generate Batch Predictions"):
                df['Predicted_Sales'] = model.predict(df[features])
                st.write("### Prediction Results Preview:", df[['Store', 'Date', 'Predicted_Sales']].head())
                
                fig, ax = plt.subplots(figsize=(10, 4))
                sns.lineplot(data=df, x='Date', y='Predicted_Sales', ax=ax, color='teal')
                plt.xticks(rotation=45)
                st.pyplot(fig)
                
                st.download_button("Download Predictions CSV", df.to_csv(index=False), "sales_predictions.csv", "text/csv")
