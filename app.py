from flask import Flask, render_template, jsonify, request
import requests
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Mosquito recognition (YOLO) API: /api/mosquito/status, /api/mosquito/detect
from mosquito_api import mosquito_bp
app.register_blueprint(mosquito_bp)


# =========================================================
# HOME / DASHBOARD
# =========================================================

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


# =========================================================
# OTHER PAGES
# =========================================================

@app.route("/mosquito")
def mosquito():
    return render_template("mosquito.html")


@app.route("/risk")
def risk():
    return render_template("risk.html")


@app.route("/forecast")
def forecast():
    return render_template("forecast.html")


@app.route("/hotspots")
def hotspots():
    return render_template("hotspots.html")


@app.route("/intelligence")
def intelligence():
    return render_template("intelligence.html")


# =========================================================
# AI INTELLIGENCE CHATBOT
# =========================================================

@app.route("/api/intelligence", methods=["POST"])
def ai_intelligence():

    try:

        data = request.get_json()

        user_message = data.get("message", "").strip()

        if not user_message:

            return jsonify({
                "error": "Message is required"
            }), 400


        api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not api_key:

            return jsonify({
                "error": "Gemini API key is not configured"
            }), 500


        system_prompt = """
You are the AI Intelligence Assistant for the
Intelligent Vector-Borne Disease Platform (IVDP).

Your role is to provide clear, concise and useful
information about:

- Dengue
- Malaria
- Chikungunya
- Zika
- Mosquito species
- Mosquito breeding
- Environmental risk
- Temperature
- Humidity
- Rainfall
- Disease outbreaks
- Disease surveillance
- GIS hotspot analysis
- Preventive measures
- Public health recommendations

The IVDP platform combines:

Computer Vision,
Machine Learning,
Time-Series Forecasting,
GIS,
and Generative AI.

The platform uses environmental conditions such as
temperature, humidity and rainfall to estimate
vector-borne disease risk.

Answer in a professional but easy-to-understand way.

Do not claim that your response is a medical diagnosis.

If a user asks about an emergency medical situation,
recommend consulting a qualified healthcare professional.

Keep answers concise unless the user asks for details.
"""


        prompt = system_prompt + """

USER QUESTION:
""" + user_message


        # -----------------------------------------
        # GEMINI API
        # -----------------------------------------

        models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite"
        ]

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        }

        last_error = ""


        for model in models:

            url = (
                "https://generativelanguage.googleapis.com/"
                "v1beta/models/"
                + model +
                ":generateContent"
            )


            payload = {

                "contents": [

                    {
                        "parts": [

                            {
                                "text": prompt
                            }

                        ]
                    }

                ],

                "generationConfig": {

                    "maxOutputTokens": 700

                }

            }


            response = requests.post(

                url,

                headers=headers,

                json=payload,

                timeout=30

            )


            if response.ok:

                result = response.json()


                reply = (
                    result
                    ["candidates"][0]
                    ["content"]["parts"][0]
                    ["text"]
                )


                return jsonify({

                    "reply": reply

                })


            last_error = response.text
            print(f"[Gemini API Error] model={model} status={response.status_code} body={last_error}")


        return jsonify({

            "error": "AI service unavailable",
            "details": last_error

        }), 503


    except Exception as e:

        print(f"[Gemini API Exception] {str(e)}")
        return jsonify({

            "error": "AI request failed",
            "details": str(e)

        }), 500


# =========================================================
# ENVIRONMENTAL RISK CALCULATOR
# =========================================================

def calculate_environmental_risk(temperature, humidity, rainfall):

    # -----------------------------------------------------
    # TEMPERATURE SCORE
    # -----------------------------------------------------

    if 26 <= temperature <= 30:
        temperature_score = 100

    elif 24 <= temperature < 26:
        temperature_score = 85

    elif 30 < temperature <= 32:
        temperature_score = 85

    elif 22 <= temperature < 24:
        temperature_score = 65

    elif 32 < temperature <= 35:
        temperature_score = 65

    else:
        temperature_score = 40


    # -----------------------------------------------------
    # HUMIDITY SCORE
    # -----------------------------------------------------

    if humidity < 40:
        humidity_score = 30

    elif humidity < 50:
        humidity_score = 45

    elif humidity < 60:
        humidity_score = 60

    elif humidity < 70:
        humidity_score = 72

    elif humidity < 80:
        humidity_score = 85

    elif humidity <= 90:
        humidity_score = 95

    else:
        humidity_score = 80


    # -----------------------------------------------------
    # RAINFALL SCORE
    # -----------------------------------------------------

    if rainfall <= 0:
        rainfall_score = 20

    elif rainfall < 10:
        rainfall_score = 30 + (rainfall * 2)

    elif rainfall < 25:
        rainfall_score = 50 + ((rainfall - 10) * 1.5)

    elif rainfall < 50:
        rainfall_score = 72 + ((rainfall - 25) * 0.8)

    elif rainfall < 80:
        rainfall_score = 92 + ((rainfall - 50) * 0.25)

    else:
        rainfall_score = 100


    rainfall_score = min(round(rainfall_score), 100)


    # -----------------------------------------------------
    # FINAL ENVIRONMENTAL VECTOR RISK INDEX
    # -----------------------------------------------------

    risk_score = (
        temperature_score * 0.40
        + humidity_score * 0.30
        + rainfall_score * 0.30
    )

    risk_score = round(risk_score)


    # -----------------------------------------------------
    # RISK LEVEL
    # -----------------------------------------------------

    if risk_score >= 80:
        risk_level = "VERY HIGH"

    elif risk_score >= 65:
        risk_level = "HIGH"

    elif risk_score >= 45:
        risk_level = "MODERATE"

    else:
        risk_level = "LOW"


    return {
        "score": risk_score,
        "level": risk_level,
        "temperature_score": temperature_score,
        "humidity_score": humidity_score,
        "rainfall_score": rainfall_score
    }


# =========================================================
# WEATHER API
# =========================================================

@app.route("/api/weather")
def weather():

    latitude = 17.3850
    longitude = 78.4867

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation",
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
        "forecast_days": 7,
        "timezone": "auto"
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        # -------------------------------------------------
        # EXTRACT WEATHER DATA
        # -------------------------------------------------

        temperature = data["current"]["temperature_2m"]

        humidity = data["current"]["relative_humidity_2m"]

        current_rainfall = data["current"]["precipitation"]

        rainfall = data["daily"]["precipitation_sum"]

        total_rainfall = sum(rainfall)


        # -------------------------------------------------
        # CALCULATE RISK
        # -------------------------------------------------

        risk = calculate_environmental_risk(
            temperature,
            humidity,
            total_rainfall
        )


        # -------------------------------------------------
        # RETURN DATA
        # -------------------------------------------------

        return jsonify({

            "location": {
                "latitude": latitude,
                "longitude": longitude
            },

            "weather": {
                "temperature": temperature,
                "humidity": humidity,
                "current_rainfall": current_rainfall,
                "seven_day_rainfall": round(total_rainfall, 1)
            },

            "risk": {
                "score": risk["score"],
                "level": risk["level"]
            },

            "components": {
                "temperature_score": risk["temperature_score"],
                "humidity_score": risk["humidity_score"],
                "rainfall_score": risk["rainfall_score"]
            },

            "forecast": {
                "dates": data["daily"]["time"],
                "rainfall": rainfall,
                "max_temperature": data["daily"]["temperature_2m_max"],
                "min_temperature": data["daily"]["temperature_2m_min"]
            }

        })


    except requests.exceptions.RequestException as e:

        return jsonify({
            "error": "Unable to fetch weather data",
            "details": str(e)
        }), 500


# =========================================================
# TELANGANA DISTRICTS
# =========================================================

DISTRICTS = [

    {"name": "Adilabad", "lat": 19.6641, "lon": 78.5320},
    {"name": "Bhadradri Kothagudem", "lat": 17.5540, "lon": 80.6190},
    {"name": "Hanumakonda", "lat": 18.0000, "lon": 79.5800},
    {"name": "Hyderabad", "lat": 17.3850, "lon": 78.4867},
    {"name": "Jagtial", "lat": 18.7940, "lon": 78.9160},
    {"name": "Jangaon", "lat": 17.7220, "lon": 79.1520},
    {"name": "Jayashankar Bhupalpally", "lat": 18.4390, "lon": 79.8470},
    {"name": "Jogulamba Gadwal", "lat": 16.2340, "lon": 77.7950},
    {"name": "Kamareddy", "lat": 18.3200, "lon": 78.3410},
    {"name": "Karimnagar", "lat": 18.4386, "lon": 79.1288},
    {"name": "Khammam", "lat": 17.2473, "lon": 80.1514},
    {"name": "Kumuram Bheem", "lat": 19.3600, "lon": 79.2900},
    {"name": "Mahabubabad", "lat": 17.5970, "lon": 80.0020},
    {"name": "Mahabubnagar", "lat": 16.7488, "lon": 77.9850},
    {"name": "Mancherial", "lat": 18.8756, "lon": 79.4591},
    {"name": "Medak", "lat": 18.0450, "lon": 78.2600},
    {"name": "Medchal-Malkajgiri", "lat": 17.6300, "lon": 78.4800},
    {"name": "Mulugu", "lat": 18.1900, "lon": 79.9400},
    {"name": "Nagarkurnool", "lat": 16.4820, "lon": 78.3240},
    {"name": "Nalgonda", "lat": 17.0575, "lon": 79.2684},
    {"name": "Narayanpet", "lat": 16.7470, "lon": 77.4950},
    {"name": "Nirmal", "lat": 19.0960, "lon": 78.3440},
    {"name": "Nizamabad", "lat": 18.6725, "lon": 78.0941},
    {"name": "Peddapalli", "lat": 18.6130, "lon": 79.3740},
    {"name": "Rajanna Sircilla", "lat": 18.3880, "lon": 78.8100},
    {"name": "Rangareddy", "lat": 17.3200, "lon": 78.3000},
    {"name": "Sangareddy", "lat": 17.6280, "lon": 78.0830},
    {"name": "Siddipet", "lat": 18.1010, "lon": 78.8520},
    {"name": "Suryapet", "lat": 17.1415, "lon": 79.6236},
    {"name": "Vikarabad", "lat": 17.3380, "lon": 77.9040},
    {"name": "Wanaparthy", "lat": 16.3620, "lon": 78.0620},
    {"name": "Warangal", "lat": 17.9689, "lon": 79.5941},
    {"name": "Yadadri Bhuvanagiri", "lat": 17.5200, "lon": 78.8900}

]


# =========================================================
# TELANGANA HOTSPOTS API
# =========================================================

@app.route("/api/hotspots")
def hotspots_api():

    results = []


    for district in DISTRICTS:

        try:

            params = {
                "latitude": district["lat"],
                "longitude": district["lon"],
                "current": "temperature_2m,relative_humidity_2m,precipitation",
                "daily": "precipitation_sum",
                "forecast_days": 7,
                "timezone": "auto"
            }


            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params=params,
                timeout=10
            )

            response.raise_for_status()

            data = response.json()


            # -------------------------------------------------
            # WEATHER
            # -------------------------------------------------

            temperature = data["current"]["temperature_2m"]

            humidity = data["current"]["relative_humidity_2m"]

            current_rainfall = data["current"]["precipitation"]

            rainfall = data["daily"]["precipitation_sum"]

            total_rainfall = sum(rainfall)


            # -------------------------------------------------
            # RISK CALCULATION
            # -------------------------------------------------

            risk = calculate_environmental_risk(
                temperature,
                humidity,
                total_rainfall
            )


            # -------------------------------------------------
            # STORE RESULT
            # -------------------------------------------------

            results.append({

                "name": district["name"],

                "latitude": district["lat"],

                "longitude": district["lon"],

                "temperature": temperature,

                "humidity": humidity,

                "current_rainfall": current_rainfall,

                "seven_day_rainfall": round(total_rainfall, 1),

                "temperature_score": risk["temperature_score"],

                "humidity_score": risk["humidity_score"],

                "rainfall_score": risk["rainfall_score"],

                "risk_score": risk["score"],

                "risk_level": risk["level"]

            })


        except Exception as e:

            results.append({

                "name": district["name"],

                "latitude": district["lat"],

                "longitude": district["lon"],

                "error": True,

                "message": str(e)

            })


    return jsonify({

        "state": "Telangana",

        "total_districts": len(DISTRICTS),

        "locations": results

    })


@app.route("/api/location-weather")
def location_weather():

    try:
        latitude = float(request.args.get("latitude"))
        longitude = float(request.args.get("longitude"))

        url = "https://api.open-meteo.com/v1/forecast"

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,precipitation",
            "daily": "precipitation_sum",
            "forecast_days": 7,
            "timezone": "auto"
        }

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        temperature = data["current"]["temperature_2m"]
        humidity = data["current"]["relative_humidity_2m"]
        current_rainfall = data["current"]["precipitation"]

        rainfall = data["daily"]["precipitation_sum"]
        total_rainfall = sum(rainfall)

        risk = calculate_environmental_risk(
            temperature,
            humidity,
            total_rainfall
        )

        return jsonify({
            "location": {
                "latitude": latitude,
                "longitude": longitude
            },

            "weather": {
                "temperature": temperature,
                "humidity": humidity,
                "current_rainfall": current_rainfall,
                "seven_day_rainfall": round(total_rainfall, 1)
            },

            "risk": {
                "score": risk["score"],
                "level": risk["level"]
            }
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    app.run(debug=True)