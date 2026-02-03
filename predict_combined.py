#!/usr/bin/env python3
"""
predict_combined.py

Combined weather prediction:
- Image model (TFLite): Cloudy / Rainy / Sunny
- Sensor + ML model: Rain / No Rain (scikit-learn + scaler)

Designed for Raspberry Pi 4.

Uses TensorFlow's TFLite interpreter to avoid tflite_runtime schema mismatch.
"""
import time
import numpy as np
import cv2
import joblib
import board
import adafruit_dht
import RPi.GPIO as GPIO
from picamera2 import Picamera2
from PIL import Image
import tensorflow as tf
import spidev

# ======================================================
# PATHS
# ======================================================
CNN_MODEL_PATH = "weather_model.h5"
RAIN_MODEL_PKL = "final_rain_model.pkl"
SCALER_PKL = "final_scaler.pkl"

IMG_SIZE = 380
CLASS_NAMES = ["Cloudy", "Rainy", "Sunny"]
CNN_CONF_THRESH = 0.60
FRAME_SAVE_INTERVAL = 5  # seconds

# ======================================================
# MCP3008 SETUP (SPI)
# ======================================================
spi = spidev.SpiDev()
spi.open(0, 0)                 # SPI bus 0, CE0
spi.max_speed_hz = 1350000

SOIL_CH = 0     # MCP3008 CH0 = Moisture sensor AO
RAIN_CH = 1     # MCP3008 CH1 = Rain sensor AO

# Calibrated from your data:
# Dry ~ 840-860, Wet ~ 890-915  => RAIN if > 880
RAIN_THRESHOLD = 840

# Soil calibration (tune later)
# Typical: dry is higher ADC, wet is lower ADC
SOIL_DRY_ADC = 900
SOIL_WET_ADC = 300


def read_adc(ch):
    r = spi.xfer2([1, (8 + ch) << 4, 0])
    return ((r[1] & 3) << 8) + r[2]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def soil_percent_from_adc(adc):
    # Map ADC to 0–100% moisture
    # Wet -> 100%, Dry -> 0%
    pct = (SOIL_DRY_ADC - adc) / float(SOIL_DRY_ADC - SOIL_WET_ADC) * 100.0
    return clamp(pct, 0, 100)


def rain_detected_adc(adc):
    # YOUR sensor: higher ADC => more water
    return adc < RAIN_THRESHOLD


# ======================================================
# LOAD MODELS
# ======================================================
print("📥 Loading CNN model...")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
print("✅ CNN model loaded")

print("📥 Loading ML rain model...")
rain_model = joblib.load(RAIN_MODEL_PKL)
scaler = joblib.load(SCALER_PKL)
print("✅ ML rain model loaded")


def predict_rain_ml(temp, hum):
    X = np.array([[temp - 1, temp + 1, hum]])
    X = scaler.transform(X)
    return "Rain" if int(rain_model.predict(X)[0]) == 1 else "No Rain"


# ======================================================
# CAMERA SETUP
# ======================================================
cam = Picamera2()
cam.configure(cam.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)}
))
cam.start()
time.sleep(2)
print("📷 Camera started")


# ======================================================
# DHT22 SENSOR
# ======================================================
GPIO.setmode(GPIO.BCM)
dht = adafruit_dht.DHT22(board.D4, use_pulseio=False)
print("✅ DHT22 started")


# ======================================================
# FUSION LOGIC
# ======================================================
def fuse_decision(rain_hw, cnn_label, cnn_conf, ml_label):
    # If rain sensor says rain -> final rain
    if rain_hw:
        return "RAIN"

    votes_rain = 0
    votes_no = 0

    # CNN vote only if confident
    if cnn_conf >= CNN_CONF_THRESH:
        if cnn_label == "Rainy":
            votes_rain += 1
        elif cnn_label == "Sunny":
            votes_no += 1

    # ML vote always
    if ml_label == "Rain":
        votes_rain += 1
    else:
        votes_no += 1

    return "RAIN" if votes_rain >= 2 else "NO RAIN"


# ======================================================
# IRRIGATION DECISION (YOUR RULES)
# ======================================================
def irrigation_decision(final_decision, soil_moisture_pct):
    # Your rule: if NO RAIN and soil >= 40 -> water
    if final_decision == "NO RAIN":
        if soil_moisture_pct >= 40:
            return "WATER PLANTS"
    return "DON'T WATER PLANTS"


# ======================================================
# MAIN LOOP
# ======================================================
print("\n🚀 Weather AI running (headless)\n")

last_save = 0

try:
    while True:
        frame = cam.capture_array()

        # ---------- CNN ----------
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        preds = cnn_model.predict(img, verbose=0)[0]
        idx = np.argmax(preds)
        cnn_label = CLASS_NAMES[idx]
        cnn_conf = float(preds[idx])

        # ---------- DHT22 ----------
        try:
            temp = dht.temperature
            hum = dht.humidity
            if temp is None or hum is None:
                time.sleep(1)
                continue
        except RuntimeError:
            time.sleep(1)
            continue

        # ---------- MCP3008 sensors ----------
        soil_adc = read_adc(SOIL_CH)
        rain_adc = read_adc(RAIN_CH)

        soil_pct = soil_percent_from_adc(soil_adc)
        rain_hw = rain_detected_adc(rain_adc)

        # ---------- ML Model ----------
        ml_label = predict_rain_ml(temp, hum)

        # ---------- Fusion ----------
        final_decision = fuse_decision(rain_hw, cnn_label, cnn_conf, ml_label)

        # ---------- Irrigation ----------
        irrigation = irrigation_decision(final_decision, soil_pct)

        # ---------- Save image ----------
        if time.time() - last_save > FRAME_SAVE_INTERVAL:
            overlay = (
                f"{cnn_label}({cnn_conf*100:.1f}%) | "
                f"RAIN_ADC:{rain_adc} | SOIL:{soil_pct:.0f}% | "
                f"{final_decision} | {irrigation}"
            )
            cv2.putText(frame, overlay, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imwrite("latest_frame.jpg", frame)
            last_save = time.time()

        # ---------- Console ----------
        print("\n==============================")

        print(f"🌡 Temp        : {temp:.1f} °C")
        print(f"💧 Humidity    : {hum:.1f} %")
        print(f"🌧 Rain ADC    : {rain_adc} → {'RAIN' if rain_hw else 'No Rain'}")
        print(f"🌱 Soil ADC    : {soil_adc} → {soil_pct:.0f}%")
        print(f"🖼 CNN         : {cnn_label} ({cnn_conf:.2f})")
        print(f"🤖 ML Model    : {ml_label}")
        print(f"✅ FINAL       : {final_decision}")
        print(f"🚿 IRRIGATION  : {irrigation}")
        print("==============================")

        time.sleep(2)

except KeyboardInterrupt:
    print("\n🛑 Stopped by user")

finally:
    cam.stop()
    spi.close()
    GPIO.cleanup()

