# ⚡ Energy Bill Forecaster

## Project Overview
The Energy Bill Forecaster is a Machine Learning project that predicts monthly household electricity consumption (units) and estimates the electricity bill. It uses household size, appliance usage, air-conditioner and fan usage, average temperature, month, and the previous month's consumption.

This project moves into a new domain — household energy — while building on data analysis, regression modelling, and Streamlit app development.

## App Screenshot

![Energy Bill Forecaster Streamlit app](images/app-screenshot.svg)

## Objectives
- Predict monthly electricity units consumed.
- Estimate the monthly electricity bill from a user-selected tariff.
- Analyse how temperature and appliance usage affect consumption.
- Help households plan usage and reduce unnecessary electricity costs.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook
- Streamlit
- Joblib

## Machine Learning Algorithm
Random Forest Regressor, with a preprocessing pipeline for missing values.

Model performance is reported using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Features
1. Data preprocessing and missing-value handling.
2. Exploratory analysis of electricity consumption.
3. Machine Learning model training and evaluation.
4. Monthly units prediction.
5. Bill estimation using a tariff per unit.
6. Interactive Streamlit web application.

## Project Structure
```text
Energy-Bill-Forecaster/
├── app.py
├── energy_bill_eda.ipynb
├── model.py
├── requirements.txt
├── README.md
├── images/
│   └── app-screenshot.svg
└── dataset/
    └── energy_data.csv
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python model.py
```

Launch the application:

```bash
streamlit run app.py
```

Open the exploratory data analysis notebook:

```bash
jupyter notebook energy_bill_eda.ipynb
```

## Dataset
The included dataset contains 240 synthetic monthly household records created for learning and portfolio purposes. It can be replaced with real, verified household electricity data using the same columns.

## Future Enhancements
- Live weather API integration.
- Smart-meter data integration.
- Appliance-wise consumption breakdown.
- Monthly usage alerts and saving suggestions.
- SQL database integration.
- Power BI dashboard.

## Author
Thaarakesh

## Project Status
Academic and portfolio prototype.
