# Chennai AQI Forecasting & Personalized Health Alerts

Next-day Air Quality Index (AQI) forecasting for five Chennai monitoring stations
(Kodungaiyur, Koyambedu, Perungudi, Royapuram, Manali), combining daily pollutant
readings with weather data, plus a Flask web app that shows live AQI,
tomorrow's forecast and personalized health alerts.

## Project structure

| Path | What it is |
|------|------------|
| `Chennai_AQI_Full_Pipeline-2.ipynb` | Full pipeline: data cleaning, feature engineering, model training and comparison (Persistence, ARIMA, Random Forest, XGBoost, ANN, LSTM), live data feed and health alerts |
| `chennai_aqi_weather_merged.csv` | Historical daily pollutant + weather data (2023 onward), used for training |
| `chennai_live_history.csv` | Sample of live daily readings collected from Open-Meteo |
| `model_comparison.png` | Model comparison chart from the notebook |
| `chennai_aqi_health_alert.html` | Standalone health alert page exported from the notebook |
| `chennai_aqi_flask/` | Flask web app |
| `chennai_aqi_flask/train_model.py` | Retrains the deployed Random Forest model |
| `chennai_aqi_flask/models/aqi_model.pkl` | Trained model used by the app (see `models/README.md`) |
| `chennai_aqi_flask/utils/` | Live data fetch (Open-Meteo), forecasting and health alert logic |

## Run the web app

```bash
cd chennai_aqi_flask
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000, pick a station, and see today's AQI, tomorrow's
forecast and a health alert tailored to age and health conditions.

To retrain the model, run this from inside `chennai_aqi_flask/` (it reads the CSV from the current folder):

```bash
cp ../chennai_aqi_weather_merged.csv .
python train_model.py
```

## Data sources

- Historical data (`chennai_aqi_weather_merged.csv`): daily pollutant readings (SO2, NO2, CO, PM2.5, PM10)
  for the five stations, merged with daily weather (temperature, humidity, wind speed and direction,
  precipitation, surface pressure)
- Live data: Open-Meteo Air Quality and Forecast APIs (free, no API key needed)

AQI is computed with the CPCB National AQI breakpoints.
