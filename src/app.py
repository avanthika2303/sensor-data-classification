r"""
app.py
------
Simple local web dashboard (virtual real-time setup) for occupancy prediction.

- Loads the saved best model through src/predict.py
- Accepts sensor inputs from a web page
- Returns Occupied/Unoccupied prediction instantly

Run from project root:
    .\.venv\Scripts\python.exe src/app.py

Then open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template_string, request

from predict import predict_occupancy


app = Flask(__name__)


HTML_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Occupancy Prediction Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f6f8fb; margin: 0; padding: 24px; color: #1f2937; }
    .container { max-width: 900px; margin: 0 auto; }
    .card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 16px; }
    h1 { margin-top: 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
    label { display: block; font-weight: bold; margin-bottom: 6px; }
    input[type="range"] { width: 100%; }
    input[type="number"] { width: 100%; padding: 8px; box-sizing: border-box; }
    .value { font-size: 14px; color: #4b5563; margin-top: 4px; }
    button { background: #2563eb; color: white; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-size: 15px; }
    button:hover { background: #1d4ed8; }
    .result { font-size: 24px; font-weight: bold; margin: 8px 0; }
    .occupied { color: #b45309; }
    .unoccupied { color: #047857; }
    .muted { color: #6b7280; font-size: 14px; }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    pre { background: #f3f4f6; padding: 12px; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Virtual Occupancy Prediction Dashboard</h1>
      <p class="muted">Simulate sensor readings and get a real-time prediction from the trained ML model (no physical sensors needed).</p>
    </div>

    <div class="card">
      <div class="grid">
        <div>
          <label for="temperature">Temperature (°C)</label>
          <input id="temperature" type="range" min="15" max="30" step="0.1" value="23.0" oninput="sync('temperature')">
          <input id="temperature_num" type="number" min="15" max="30" step="0.1" value="23.0" oninput="syncNum('temperature')">
        </div>
        <div>
          <label for="humidity">Humidity (%)</label>
          <input id="humidity" type="range" min="10" max="45" step="0.1" value="27.0" oninput="sync('humidity')">
          <input id="humidity_num" type="number" min="10" max="45" step="0.1" value="27.0" oninput="syncNum('humidity')">
        </div>
        <div>
          <label for="light">Light (Lux)</label>
          <input id="light" type="range" min="0" max="1000" step="1" value="400" oninput="sync('light')">
          <input id="light_num" type="number" min="0" max="1000" step="1" value="400" oninput="syncNum('light')">
        </div>
        <div>
          <label for="co2">CO2 (ppm)</label>
          <input id="co2" type="range" min="350" max="2000" step="1" value="700" oninput="sync('co2')">
          <input id="co2_num" type="number" min="350" max="2000" step="1" value="700" oninput="syncNum('co2')">
        </div>
      </div>
      <div class="row" style="margin-top:16px;">
        <button onclick="predict()">Predict Occupancy</button>
        <button onclick="setOccupied()" style="background:#b45309;">Sample Occupied</button>
        <button onclick="setUnoccupied()" style="background:#047857;">Sample Unoccupied</button>
        <label class="muted"><input id="auto" type="checkbox" checked onchange="predict()"> Auto-predict on change</label>
      </div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Prediction Result</h2>
      <div id="result" class="result">Loading...</div>
      <div id="confidence" class="muted"></div>
      <div id="details" class="muted" style="margin-top:8px;"></div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">How to use</h3>
      <p class="muted">Move the sliders to simulate sensor readings. The app sends the values to the saved ML model and shows the prediction. Try low light + low CO2 for unoccupied, and high light + higher CO2 for occupied.</p>
    </div>
  </div>

<script>
function sync(id) {
  const v = document.getElementById(id).value;
  document.getElementById(id + '_num').value = v;
  if (document.getElementById('auto').checked) predict();
}
function syncNum(id) {
  const v = document.getElementById(id + '_num').value;
  document.getElementById(id).value = v;
  if (document.getElementById('auto').checked) predict();
}
function setOccupied() {
  setValues(23.18, 27.27, 426, 721.25);
}
function setUnoccupied() {
  setValues(20.0, 23.0, 0, 450);
}
function setValues(t,h,l,c) {
  document.getElementById('temperature').value = t; document.getElementById('temperature_num').value = t;
  document.getElementById('humidity').value = h; document.getElementById('humidity_num').value = h;
  document.getElementById('light').value = l; document.getElementById('light_num').value = l;
  document.getElementById('co2').value = c; document.getElementById('co2_num').value = c;
  predict();
}
async function predict() {
  const payload = {
    temperature: parseFloat(document.getElementById('temperature').value),
    humidity: parseFloat(document.getElementById('humidity').value),
    light: parseFloat(document.getElementById('light').value),
    co2: parseFloat(document.getElementById('co2').value)
  };
  const resEl = document.getElementById('result');
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) {
      resEl.className = 'result';
      resEl.textContent = 'Error: ' + (data.error || 'Unknown error');
      document.getElementById('confidence').textContent = '';
      document.getElementById('details').textContent = '';
      return;
    }
    resEl.textContent = data.label + ' (' + data.prediction + ')';
    resEl.className = 'result ' + (data.prediction === 1 ? 'occupied' : 'unoccupied');
    if (data.probability_occupied !== undefined) {
      document.getElementById('confidence').textContent =
        'Confidence — Occupied: ' + (data.probability_occupied*100).toFixed(2) + '% | Unoccupied: ' + (data.probability_unoccupied*100).toFixed(2) + '%';
    } else {
      document.getElementById('confidence').textContent = '';
    }
    document.getElementById('details').textContent = 'Model: ' + data.model_path;
  } catch (err) {
    resEl.className = 'result';
    resEl.textContent = 'Error: Could not connect to prediction server.';
    document.getElementById('confidence').textContent = '';
  }
}
predict();
</script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(HTML_PAGE)


@app.post("/predict")
def predict_api():
    try:
        data = request.get_json(force=True)
        result = predict_occupancy(
            temperature=float(data["temperature"]),
            humidity=float(data["humidity"]),
            light=float(data["light"]),
            co2=float(data["co2"]),
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    # debug=False for a simple local demo; use host 127.0.0.1 for local-only access.
    app.run(host="127.0.0.1", port=5000, debug=False)
