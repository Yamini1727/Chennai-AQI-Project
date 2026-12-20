
from flask import Flask, render_template, request, jsonify

from utils.live_data import STATIONS, get_station_history
from utils.forecast import forecast_next_day
from utils.health_alert import get_personalized_alert, categorize

app = Flask(__name__)


def _to_py(val):
    """Cast numpy/pandas scalars to native Python types for JSON serialization."""
    if val is None:
        return None
    try:
        import pandas as pd
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(val, "item"):
        return val.item()
    return val



@app.route("/")
def index():
    return render_template("index.html", stations=list(STATIONS.keys()))


@app.route("/api/live/<station>")
def api_live(station):
    """Fetches 30 days of live history for a station, computes today's CPCB
    AQI and tomorrow's forecast from the trained model."""
    try:
        history = get_station_history(station, days_back=30)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Live data fetch failed: {e}"}), 502

    if history.empty:
        return jsonify({"error": "No live data available for this station right now."}), 502

    latest = history.iloc[-1]
    today_aqi = _to_py(latest["AQI Value"])
    today_cat = categorize(today_aqi) if today_aqi is not None else None

    forecast_aqi, method, n_days = forecast_next_day(history, station)
    forecast_cat = categorize(forecast_aqi) if forecast_aqi is not None else None

    return jsonify({
        "station": station,
        "date": str(latest["Date"]),
        "days_of_live_history": int(n_days),
        "today_aqi": today_aqi,
        "today_category": today_cat,
        "forecast_aqi": forecast_aqi,
        "forecast_category": forecast_cat,
        "forecast_method": method,
        "pollutants": {
            "PM2.5": _to_py(latest["PM2.5"]), "PM10": _to_py(latest["PM10"]),
            "SO2": _to_py(latest["SO2"]), "NO2": _to_py(latest["NO2"]), "CO": _to_py(latest["CO"]),
        },
        "weather": {
            "T2M": _to_py(latest["T2M"]), "RH2M": _to_py(latest["RH2M"]),
            "WS2M": _to_py(latest["WS2M"]), "PS": _to_py(latest["PS"]),
        },
    })


@app.route("/api/alert", methods=["POST"])
def api_alert():
    """Personalized alert: expects JSON {station, forecast_aqi, age, conditions[]}."""
    data = request.get_json(force=True)

    station = data.get("station")
    forecast_aqi = data.get("forecast_aqi")
    age = data.get("age")
    conditions = data.get("conditions", [])

    if forecast_aqi is None:
        return jsonify({"error": "forecast_aqi is required"}), 400

    result = get_personalized_alert(float(forecast_aqi), age, conditions, station)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
