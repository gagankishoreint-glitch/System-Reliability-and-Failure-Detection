
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_PATH = PROJECT_ROOT / "data" / "raw" / "HDFS.log"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "api_predictions.ndjson"

API_URL = "http://127.0.0.1:8001/predict/log"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not LOG_PATH.exists():
    raise FileNotFoundError(f"Log file not found: {LOG_PATH}")

print(f"Uploading: {LOG_PATH}")
print(f"File size: {LOG_PATH.stat().st_size / (1024**3):.2f} GiB")

with LOG_PATH.open("rb") as log_file:
    with requests.post(
        API_URL,
        data=log_file,
        headers={"Content-Type": "text/plain"},
        stream=True,
        timeout=(30, 3600),
    ) as response:

        response.raise_for_status()

        with OUTPUT_PATH.open("w", encoding="utf-8") as output:
            for line in response.iter_lines():
                if line:
                    output.write(line.decode("utf-8") + "\n")

print(f"Predictions saved to: {OUTPUT_PATH}")

