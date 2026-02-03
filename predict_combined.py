#!/usr/bin/env python3
"""
predict_combined.py

Combined weather prediction:
- Image model (TFLite): Cloudy / Rainy / Sunny
- Sensor + ML model: Rain / No Rain (scikit-learn + scaler)

Designed for Raspberry Pi 4.

Uses TensorFlow's TFLite interpreter to avoid tflite_runtime schema mismatch.
"""
import os
import time
import numpy as np
import joblib
from PIL import Image

# Sensors (optional)
import board
import adafruit_dht
import RPi.GPIO as GPIO

import tensorflow as tf


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMAGES_DIR = os.path.join(BASE_DIR, "images")

TFLITE_MODEL = os.path.join(MODELS_DIR, "weather_model.tflite")
RAIN_MODEL_PKL = os.path.join(MODELS_DIR, "rain_model.pkl")
SCALER_PKL = os.path.join(MODELS_DIR, "scaler.pkl")
CAPTURED_JPG = os.path.join(IMAGES_DIR, "captured.jpg")

CLASS_NAMES = ["Cloudy", "Rainy", "Sunny"]
IMG_SIZE = 380

print("📥 Loading TFLite CNN model...")
if not os.path.exists(TFLITE_MODEL):
    raise FileNotFoundError(f"Missing TFLite model: {TFLITE_MODEL}")

interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("✅ TFLite CNN model loaded.")


def predict_image(img_path: str):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)

    # Ensure dtype matches model input
    x = x.astype(input_details[0]["dtype"])

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]["index"])

    idx = int(np.argmax(pred[0]))
    confidence = float(pred[0][idx])
    return CLASS_NAMES[idx], confidence


print("📥 Loading rain prediction model...")
if not os.path.exists(RAIN_MODEL_PKL):
    raise FileNotFoundError(f"Missing rain model: {RAIN_MODEL_PKL}")
if not os.path.exists(SCALER_PKL):
    raise FileNotFoundError(f"Missing scaler: {SCALER_PKL}")

rain_model = joblib.load(RAIN_MODEL_PKL)
scaler = joblib.load(SCALER_PKL)
print("✅ Rain model loaded.")


def predict_rain(min_temp, max_temp, humidity_3pm):
    X = np.array([[min_temp, max_temp, humidity_3pm]], dtype=np.float32)
    X_scaled = scaler.transform(X)
    pred = rain_model.predict(X_scaled)[0]
    return "Rain" if int(pred) == 1 else "No Rain"


# DHT22 (GPIO4)
DHT_PIN = board.D4
dht22 = adafruit_dht.DHT22(DHT_PIN, use_pulseio=False)

# Soil moisture digital (GPIO17)
GPIO.setmode(GPIO.BCM)
MOISTURE_PIN = 17
GPIO.setup(MOISTURE_PIN, GPIO.IN)


def read_soil_moisture_pct():
    value = GPIO.input(MOISTURE_PIN)  # 0=dry, 1=wet (varies by sensor)
    return 20 if value == 0 else 80


print("🚀 System running...\n")
os.makedirs(IMAGES_DIR, exist_ok=True)

try:
    while True:
        try:
            temp = dht22.temperature
            humidity = dht22.humidity

            if temp is None or humidity is None:
                print("⚠️ DHT22 read failed... retrying")
                time.sleep(2)
                continue

            soil = read_soil_moisture_pct()

            min_temp = temp - 1
            max_temp = temp + 1
            rain_prediction = predict_rain(min_temp, max_temp, humidity)

            img_label, confidence = predict_image(CAPTURED_JPG)

            print("\n===========================")
            print(f"🌡 Temp: {temp:.1f}°C")
            print(f"💧 Humidity: {humidity:.1f}%")
            print(f"🌱 Soil Moisture: {soil}%")
            print(f"🖼 Weather Image: {img_label} ({confidence:.2f})")
            print(f"🌧 Rain Prediction (Sensors): {rain_prediction}")
            print("===========================\n")

        except Exception as e:
            print(f"❌ Error: {e}")

        time.sleep(5)

finally:
    GPIO.cleanup()
