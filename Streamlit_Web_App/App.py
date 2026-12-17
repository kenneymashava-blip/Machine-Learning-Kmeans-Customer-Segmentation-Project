# required python libraries

from pathlib import Path
from PIL import Image
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px

# This code insures that streamlit runs from Stream_Web_App folder

BASE_DIR = Path(__file__).resolve().parent

# Load and cache the model and the preprocessor
@st.cache_resource
def load_model():
    return [joblib.load(BASE_DIR/'kmeans_model.pkl'),joblib.load(BASE_DIR/'preprocessor.pkl')]
model = load_model()[0]
preprocessor = load_model()[1]

# Title and Welcome Picture
st.set_page_config(layout = 'wide')
st.title('Kmeans Customer Segmentation App')
picture = Image.open(BASE_DIR/'Welcome_Picture.jpg').resize((1000,200))
st.image(picture, width = 'stretch')

# Sidebar Customer Image
customer = Image.open(BASE_DIR/'Customer_Picture.png')
st.sidebar.image(customer, width = 'content')

# Welcome question
st.divider(width = 'stretch')
st.markdown('### Please enter the customer details on the left bar to predict the segment')


# Create and store the customer details in the sidebar

st.sidebar.header('Customer details')

education = st.sidebar.selectbox('Education',['Graduation', 'PhD', 'Master', 'Basic', '2n Cycle'])
marital_status = st.sidebar.selectbox('Marital Status',['Single', 'Together', 'Married', 'Divorced', 'Widow'])
annual_income = st.sidebar.number_input('Annual Income',min_value = 1500, max_value = 200000, value = 52000)
days_since_last_order = st.sidebar.number_input('Days since last order',min_value = 0, max_value = 100, value = 50)
num_discounted_purchases = st.sidebar.number_input('Number of discounted purchases',min_value = 0, max_value = 15, value = 3)
num_website_purchases = st.sidebar.number_input('Number of website purchases',min_value = 0, max_value = 30, value = 4)
num_catalog_purchases = st.sidebar.number_input('Number of catalog purchases',min_value = 0, max_value = 30, value = 3)
num_instore_purchases = st.sidebar.number_input('Number of instore purchases',min_value = 0, max_value = 30, value = 6)
num_monthly_website_visits = st.sidebar.number_input('Number of monthly website visits',min_value = 0, max_value = 30, value = 6)
total_spend = st.sidebar.number_input('Total Spend',min_value = 5, max_value = 5000, value = 610)
age = st.sidebar.number_input('Age',min_value = 30, max_value = 90, value = 58)

# divide the page into two columns
col1,col2 = st.columns(2)

# PCA Scatter plot
with col2:
    st.divider(width = 'stretch')
    pca = pd.read_csv(BASE_DIR/'pca_dataframe.csv')
    pca['clusters'] = pca['Clusters'].astype('str')
    fig = px.scatter(pca, x = 'PCA1', y = 'PCA2', 
                     color = 'clusters',
                     color_discrete_sequence = px.colors.qualitative.Vivid,
                     hover_data = ['PCA1','PCA2','clusters'],
                     labels = {'PCA1':'1st Principal Component','PCA2':'2nd Principal Component'},
                     title = 'Principal Components Analysis Scatter Plot')
    st.plotly_chart(fig)

# Customer Segmentation Prediction
with col1:
    st.divider(width = 'stretch')
    if st.button('Predict', type = 'primary'):
        
        # Create a DataFrame with the input values
        input_data_dict= {
            'Education': [education],
            'Marital_Status': [marital_status],
            'Income': [annual_income],
            'Recency': [days_since_last_order],
            'NumDealsPurchases': [num_discounted_purchases],
            'NumWebPurchases': [num_website_purchases],
            'NumCatalogPurchases': [num_catalog_purchases],
            'NumStorePurchases': [num_instore_purchases],
            'NumWebVisitsMonth': [num_monthly_website_visits],
            'Total_Spend': [total_spend],
            'Age': [age]
        }
        input_df = pd.DataFrame(input_data_dict,index = [0])

        # Dictinary to map the cluster numbers to their corresponding segment names
        clusters_dict = {
            0: 'Middle Age, Catalog and Instore Biggest Spender',
            1: 'Dormant Elderly Age Budget Customer',
            2: 'Frequent Middle Age Budget Customer',
            3: 'Highest (Online and Instore Purchases) Customer',
            4: 'Most Online and Instore Deals Purchaser',
            5: 'Elderly Age, Catalog and Instore Big Spender'
        }

        # Transform the input data using the preprocessor and make a cluster prediction using the model
        X = preprocessor.transform(input_df)
        y = model.predict(X)

        # Map the predicted cluster number to its corresponding segment name
        cluster = clusters_dict[y[0]]

        # Display the predicted cluster and segment name
        st.success(f'The predicted customer cluster is: {y[0]}')
        st.success(f'Customer Segment: {cluster}')

        st.balloons()

    else:
       st.markdown('**Please fill in all the customer details and click on Predict button.**')











