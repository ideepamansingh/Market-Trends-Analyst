# Stock Price Prediction using LSTM

import numpy as np
import pandas as pd
import yfinance as yf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error, r2_score
import streamlit as st
import plotly.graph_objects as go
import requests
from PIL import Image
from io import BytesIO


# ==================================
# APP SETTINGS AND UI CONFIGURATION
# ==================================
model_path = "best_stock_model.keras"
seq_len = 120


# UI setup
st.set_page_config(page_title="📈 Stock Price Prediction", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    h1 {
        text-align: center;
        color: #58a6ff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        padding: 1rem;
        border-radius: 10px;
        background-color: #161b22;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin: 10px;
    }
    .stMetric > div > div > div {
        color: #c9d1d9 !important;
    }
    .stMetric label {
        color: #c9d1d9 !important;
    }
    .stMetric h2 {
        color: #c9d1d9 !important;
    }
    .stMetric p {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


st.markdown("<div class='main-header'><h1>📈 US Stock Prediction Dashboard</h1></div>", unsafe_allow_html=True)


# Input field for stock symbol
stock_symbol = st.text_input('Enter US Stock Symbol:', 'AAPL').upper()


# ==================================
# DATA FETCHING AND PROCESSING
# ==================================
try:
    ticker = yf.Ticker(stock_symbol)
    info = ticker.info
    data = ticker.history(period="10y", interval="1d")
    
    if data.empty:
        st.error(f"🚫 No data found for {stock_symbol}. Please check the symbol.")
        st.stop()
except Exception as e:
    st.error(f"🚫 Could not fetch data for {stock_symbol}. Error: {e}")
    st.stop()


# ==================================
# DISPLAYING COMPANY PROFILE
# ==================================
st.subheader("📊 Company Profile")
with st.container():
    col1, col2 = st.columns([1, 4])
    with col1:
        # Load and display company logo
        if 'logo_url' in info:
            try:
                response = requests.get(info['logo_url'])
                img = Image.open(BytesIO(response.content))
                st.image(img, width=150)
            except:
                st.write("No logo available")
        
    with col2:
        st.markdown(f"<h2>{info.get('longName', 'N/A')} ({stock_symbol})</h2>", unsafe_allow_html=True)
        st.write(f"**Sector:** {info.get('sector', 'N/A')}")
        st.write(f"**Industry:** {info.get('industry', 'N/A')}")
        st.write(f"**Market Cap:** ${info.get('marketCap', 'N/A'):,.2f}")


    st.markdown(f"**Business Summary:** {info.get('longBusinessSummary', 'N/A')}")


# ==================================
# DISPLAYING CURRENT STOCK METRICS
# ==================================
st.subheader("📈 Current Stock Metrics")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(f"<div class='metric-container'><h4>Current Price</h4><p>${info.get('currentPrice', 'N/A'):,.2f}</p></div>", unsafe_allow_html=True)
with col2:
    st.markdown(f"<div class='metric-container'><h4>Previous Close</h4><p>${info.get('previousClose', 'N/A'):,.2f}</p></div>", unsafe_allow_html=True)
with col3:
    st.markdown(f"<div class='metric-container'><h4>Open</h4><p>${info.get('open', 'N/A'):,.2f}</p></div>", unsafe_allow_html=True)
with col4:
    st.markdown(f"<div class='metric-container'><h4>52-Week High</h4><p>${info.get('fiftyTwoWeekHigh', 'N/A'):,.2f}</p></div>", unsafe_allow_html=True)
with col5:
    st.markdown(f"<div class='metric-container'><h4>52-Week Low</h4><p>${info.get('fiftyTwoWeekLow', 'N/A'):,.2f}</p></div>", unsafe_allow_html=True)


# ==================================
# PREPARING DATA FOR LSTM MODEL
# ==================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[['Open', 'High', 'Low', 'Close', 'Volume']])


train_size = int(len(scaled_data) * 0.80)
test_data = scaled_data[train_size - seq_len:]


def create_sequences(dataset, seq_length=seq_len):
    X, y = [], []
    for i in range(seq_length, len(dataset)):
        X.append(dataset[i - seq_length:i])
        y.append(dataset[i, 3])
    return np.array(X), np.array(y)


X_test, y_test = create_sequences(test_data)


# ==================================
# MAKING PREDICTIONS AND DISPLAYING RESULTS
# ==================================
st.subheader("🔮 Prediction Results")
try:
    model = load_model(model_path)
    predictions = model.predict(X_test)
    
    # Invert predictions to get actual prices
    predictions = scaler.inverse_transform(np.concatenate(
        (np.zeros((predictions.shape[0], 3)), predictions, np.zeros((predictions.shape[0], 1))), axis=1))[:, 3]
    y_test_actual = scaler.inverse_transform(np.concatenate(
        (np.zeros((y_test.shape[0], 3)), y_test.reshape(-1, 1), np.zeros((y_test.shape[0], 1))), axis=1))[:, 3]


    # Metrics
    mape = mean_absolute_percentage_error(y_test_actual, predictions) * 100
    accuracy = 100 - mape
    r_squared = r2_score(y_test_actual, predictions)


    col1, col2, col3 = st.columns(3)
    col1.metric("📈 Model Accuracy", f"{accuracy:.2f}%")
    col2.metric("📉 MAPE", f"{mape:.2f}%")
    col3.metric("📊 R² Score", f"{r_squared:.4f}")


    # ======= Updated Plotly chart from Code 2 here =======
    dates = data.index[train_size:]  # corresponding dates for test data
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=y_test_actual, mode='lines', name='Actual Price', line=dict(color='#00bfa5')))
    fig.add_trace(go.Scatter(x=dates, y=predictions, mode='lines', name='Predicted Price', line=dict(color='#ff4b4b')))
    
    fig.update_layout(
        title={
            'text': f'{stock_symbol} Stock Price Prediction vs Actual',
            'y':0.9,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'},
        xaxis_title='Time', 
        yaxis_title='Price', 
        template='plotly_dark',
        height=600,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    st.plotly_chart(fig, use_container_width=True)


except FileNotFoundError:
    st.error(f"⚠️ Model file '{model_path}' not found. Please run the `train_model.py` script first to generate the model.")
except Exception as e:
    st.error(f"An error occurred during prediction: {e}")


st.markdown("---")
st.markdown("<p style='text-align:center;color:#6e7681;'>Powered by Streamlit, yfinance, and TensorFlow</p>", unsafe_allow_html=True)
