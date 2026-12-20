r"""
mqtt_sensor_publisher.py
------------------------
Virtual sensor publisher (real MQTT) for Option 3A.

Publishes simulated room sensor readings to an MQTT topic every few seconds.

Run (Terminal 1):
    .\.venv\Scripts\python.exe src/mqtt_sensor_publisher.py

Default broker: test.mosquitto.org (public test broker)
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime

import paho.mqtt.client as mqtt

# Make prints show immediately (useful when running in terminals/background).
sys.stdout.reconfigure(line_buffering=True)


BROKER_HOST = "test.mosquitto.org"
BROKER_PORT = 1883
TOPIC = "avanthika/sensor-ml/room/sensors"
PUBLISH_INTERVAL_SECONDS = 5


def generate_reading() -> dict:
    """Generate a realistic-looking virtual sensor reading."""
    # Randomly simulate occupied-like or unoccupied-like conditions.
    occupied_like = random.choice([True, False])

    if occupied_like:
        temperature = round(random.uniform(21.5, 24.0), 2)
        humidity = round(random.uniform(25.0, 35.0), 2)
        light = round(random.uniform(300, 700), 2)
        co2 = round(random.uniform(650, 1200), 2)
    else:
        temperature = round(random.uniform(19.5, 21.5), 2)
        humidity = round(random.uniform(20.0, 28.0), 2)
        light = round(random.uniform(0, 50), 2)
        co2 = round(random.uniform(400, 550), 2)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "temperature": temperature,
        "humidity": humidity,
        "light": light,
        "co2": co2,
        "simulated_condition": "occupied-like" if occupied_like else "unoccupied-like",
    }


def main() -> None:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor-publisher-avanthika")
    print(f"Connecting to MQTT broker {BROKER_HOST}:{BROKER_PORT}...")
    client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
    client.loop_start()

    print(f"Publishing virtual sensor readings to topic: {TOPIC}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            reading = generate_reading()
            payload = json.dumps(reading)
            result = client.publish(TOPIC, payload, qos=0)
            status = result.rc
            print(f"Published (rc={status}): {payload}")
            time.sleep(PUBLISH_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopping publisher...")
    finally:
        client.loop_stop()
        client.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    main()
