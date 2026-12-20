r"""
mqtt_occupancy_subscriber.py
----------------------------
MQTT subscriber + ML predictor (real MQTT) for Option 3A.

Subscribes to virtual sensor readings, loads the saved best model once,
and predicts occupancy for each incoming message.

Run (Terminal 2):
    .\.venv\Scripts\python.exe src/mqtt_occupancy_subscriber.py

Default broker: test.mosquitto.org (public test broker)
"""

from __future__ import annotations

import json
import sys

import paho.mqtt.client as mqtt

from predict import load_model, predict_occupancy

# Make prints show immediately (useful when running in terminals/background).
sys.stdout.reconfigure(line_buffering=True)


BROKER_HOST = "test.mosquitto.org"
BROKER_PORT = 1883
TOPIC = "avanthika/sensor-ml/room/sensors"


# Load the model once at startup (faster than loading per message).
MODEL, MODEL_PATH = load_model()
print(f"Loaded model: {MODEL_PATH}")


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"Connected to MQTT broker (reason_code={reason_code})")
    client.subscribe(TOPIC)
    print(f"Subscribed to topic: {TOPIC}")
    print("Waiting for sensor messages... (Press Ctrl+C to stop)\n")


def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode("utf-8")
        data = json.loads(payload)

        result = predict_occupancy(
            temperature=float(data["temperature"]),
            humidity=float(data["humidity"]),
            light=float(data["light"]),
            co2=float(data["co2"]),
        )

        print("=== Incoming Sensor Message ===")
        print(f"Timestamp   : {data.get('timestamp')}")
        print(f"Simulated   : {data.get('simulated_condition')}")
        print(f"Temperature : {data['temperature']}")
        print(f"Humidity    : {data['humidity']}")
        print(f"Light       : {data['light']}")
        print(f"CO2         : {data['co2']}")
        print(f"Prediction  : {result['prediction']} ({result['label']})")
        if "probability_occupied" in result:
            print(
                f"Confidence  : Occupied={result['probability_occupied']:.4f}, "
                f"Unoccupied={result['probability_unoccupied']:.4f}"
            )
        print()

    except Exception as e:
        print(f"Error processing message: {e}")
        print(f"Raw payload: {msg.payload!r}\n")


def main() -> None:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="occupancy-subscriber-avanthika")
    client.on_connect = on_connect
    client.on_message = on_message

    print(f"Connecting to MQTT broker {BROKER_HOST}:{BROKER_PORT}...")
    client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)

    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\nStopping subscriber...")
    finally:
        client.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    main()
