# Weather Predictor on Raspberry Pi (Camera + Sensors)

This repo runs a **combined weather prediction pipeline** on a Raspberry Pi:

1) **Image-based weather classification** (Cloudy / Rainy / Sunny) using a CNN model  
2) **Sensor-based rain/no-rain prediction** using a saved ML model (`.pkl`) + scaler  
3) Optional: reads **DHT22** (temperature + humidity) and a **digital soil-moisture sensor**

---

## Folder structure

```
weather_predictor/
├─ predict_combined.py
├─ requirements.txt
├─ models/
│  ├─ weather_model.h5          # image model (Cloudy/Rainy/Sunny)
│  ├─ final_rain_model.pkl  ,              # sensor/rain classifier (sklearn/joblib)
│  └─ final_scaler.pkl
├─ images/
│  └─ test.jpg                  # latest camera image
└─ docs/
   ├─ user_manual.pdf
   └─ screenshots/
```

---

## Hardware

- Raspberry Pi 4 (recommended 4GB+ RAM)
- Pi Camera (v1/v2/IMX219 etc.)
- DHT22 sensor (data pin on GPIO4 by default)
- Soil moisture sensor (digital output) on GPIO17 by default

---

## OS recommendations

### Recommended (least pain)
**Raspberry Pi OS 64-bit (Bookworm)**.

### If you must use Debian 13 (Trixie)
You can still run it, but camera + TFLite/TensorFlow wheels can be harder.

---

## Install (clean Pi)

### 1) System update
```bash
sudo apt update && sudo apt upgrade -y
```

### 2) Install base packages
```bash
sudo apt install -y python3 python3-venv python3-pip git
sudo apt install -y libatlas-base-dev libopenblas-dev libjpeg-dev zlib1g-dev
sudo apt install -y python3-opencv python3-rpi.gpio libgpiod-dev
sudo apt install -y python3-picamera2 libcamera-apps
```

### 3) Create project folder + venv
```bash
cd ~
mkdir -p weather_predictor && cd weather_predictor
python3 -m venv weatherenv
source weatherenv/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

### 4) Install Python dependencies
```bash
pip install -r requirements.txt
```

### 5) Sensor dependencies (optional)
```bash
pip install adafruit-blinka adafruit-circuitpython-dht
```

### 6) Camera capture command

#### Modern stack (recommended)
```bash
rpicam-still -o test.jpg --nopreview --nopreview
```

#### Legacy stack (older OS images)
```bash
sudo apt install -y libraspberrypi-bin
raspistill -o images/captured.jpg
```

### 7) Put your model files in `models/`

You need:
- `models/weather_model.tflite`
- `models/rain_model.pkl`
- `models/scaler.pkl`

### 8) Run
```bash
source weatherenv/bin/activate
python predict_combined.py
```

---

## How it works (architecture)

```mermaid
flowchart LR
  A[Camera image] --> B[Image Preprocess]
  B --> C[TFLite CNN\nCloudy/Rainy/Sunny]
  D[DHT22: temp/humidity] --> E[Feature builder]
  F[Soil moisture] --> E
  E --> G[Scaler.pkl]
  G --> H[Rain model.pkl\nRain/No Rain]
  C --> I[Console output]
  H --> I
```

---

## Troubleshooting

### `cv2.imread(...)` is None / resize assertion failed
- The image path is wrong or the file wasn’t created.
- Confirm: `ls -lh images/captured.jpg`

### `Didn't find op ... FULLY_CONNECTED version '12'`
Your TFLite runtime is older than the model schema.

This repo uses **TensorFlow’s built-in** interpreter (`tf.lite.Interpreter`) to avoid `tflite_runtime` mismatch.

### `No module named RPi`
```bash
sudo apt install -y python3-rpi.gpio
pip install RPi.GPIO
```

---

## Add screenshots for GitHub

Put screenshots in:
```
docs/screenshots/
```

Embed in README:
```md
![Run output](docs/screenshots/run_output.png)
```
