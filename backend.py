import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError


REGION = os.environ.get("AWS_REGION", "us-west-2")
REQUEST_QUEUE_NAME = os.environ.get("REQUEST_QUEUE_NAME", "1236956853-req-queue")
RESPONSE_QUEUE_NAME = os.environ.get("RESPONSE_QUEUE_NAME", "1236956853-resp-queue")
BUCKET_NAME = os.environ.get("BUCKET_NAME", "1236956853-in-bucket")
TABLE_NAME = os.environ.get("TABLE_NAME", "1236956853-dynamoDB")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.environ.get("MODEL_DIR", BASE_DIR)
MODEL_SCRIPT = os.environ.get(
    "MODEL_SCRIPT",
    os.path.join(MODEL_DIR, "face_recognition.py"),
)

PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)

POLL_WAIT_SECONDS = int(os.environ.get("POLL_WAIT_SECONDS", "1"))
ERROR_SLEEP_SECONDS = int(os.environ.get("ERROR_SLEEP_SECONDS", "1"))

sqs = boto3.client("sqs", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)
dynamodb = boto3.resource("dynamodb", region_name=REGION)

table = dynamodb.Table(TABLE_NAME)
running = True


def log(message: str) -> None:
    print(f"[backend] {message}", flush=True)


def get_queue_url(queue_name: str) -> str:
    response = sqs.get_queue_url(QueueName=queue_name)
    return response["QueueUrl"]


def validate_paths() -> None:
    if not os.path.isfile(MODEL_SCRIPT):
        raise FileNotFoundError(f"Model script not found: {MODEL_SCRIPT}")

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

    log(f"Using REGION={REGION}")
    log(f"Using REQUEST_QUEUE_NAME={REQUEST_QUEUE_NAME}")
    log(f"Using RESPONSE_QUEUE_NAME={RESPONSE_QUEUE_NAME}")
    log(f"Using BUCKET_NAME={BUCKET_NAME}")
    log(f"Using TABLE_NAME={TABLE_NAME}")
    log(f"Using MODEL_DIR={MODEL_DIR}")
    log(f"Using MODEL_SCRIPT={MODEL_SCRIPT}")
    log(f"Using PYTHON_BIN={PYTHON_BIN}")
    log(f"Using POLL_WAIT_SECONDS={POLL_WAIT_SECONDS}")


def handle_sigterm(sig, frame):
    global running
    log("Received termination signal. Shutting down gracefully.")
    running = False


signal.signal(signal.SIGTERM, handle_sigterm)
signal.signal(signal.SIGINT, handle_sigterm)


def filename_without_ext(filename: str) -> str:
    return os.path.splitext(filename)[0]


def run_inference(image_path: str) -> str:
    result = subprocess.run(
        [PYTHON_BIN, MODEL_SCRIPT, image_path],
        cwd=MODEL_DIR,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Inference failed.\n"
            f"Command: {[PYTHON_BIN, MODEL_SCRIPT, image_path]}\n"
            f"Return code: {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    prediction = result.stdout.strip()
    if not prediction:
        raise RuntimeError("Inference returned empty output.")

    return prediction


def get_cached_prediction(name_key: str):
    response = table.get_item(Key={"filename": name_key})
    item = response.get("Item")
    if item:
        return item.get("prediction")
    return None


def put_prediction_in_cache(name_key: str, prediction: str) -> None:
    table.put_item(
        Item={
            "filename": name_key,
            "prediction": prediction,
        }
    )


def send_response(filename: str, prediction: str, response_queue_url: str) -> None:
    sqs.send_message(
        QueueUrl=response_queue_url,
        MessageBody=json.dumps(
            {
                "filename": filename,
                "prediction": prediction,
            }
        ),
    )


def process_request(message, request_queue_url: str, response_queue_url: str) -> None:
    body = json.loads(message["Body"])
    filename = body["filename"]
    name_key = filename_without_ext(filename)

    log(f"Processing request for filename={filename}")

    cached_prediction = get_cached_prediction(name_key)
    if cached_prediction is not None:
        log(f"Cache hit for {filename}: {cached_prediction}")
        send_response(filename, cached_prediction, response_queue_url)

        sqs.delete_message(
            QueueUrl=request_queue_url,
            ReceiptHandle=message["ReceiptHandle"],
        )
        return

    log(f"Cache miss for {filename}. Downloading from S3.")

    suffix = os.path.splitext(filename)[1]
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name

        s3.download_file(BUCKET_NAME, filename, tmp_path)
        log(f"Downloaded s3://{BUCKET_NAME}/{filename} to {tmp_path}")

        prediction = run_inference(tmp_path)
        log(f"Inference complete for {filename}: {prediction}")

        put_prediction_in_cache(name_key, prediction)
        log(f"Stored prediction in DynamoDB for key={name_key}")

        send_response(filename, prediction, response_queue_url)
        log(f"Sent response for {filename} to response queue")

        sqs.delete_message(
            QueueUrl=request_queue_url,
            ReceiptHandle=message["ReceiptHandle"],
        )
        log(f"Deleted request message for {filename}")

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def main() -> None:
    validate_paths()

    request_queue_url = get_queue_url(REQUEST_QUEUE_NAME)
    response_queue_url = get_queue_url(RESPONSE_QUEUE_NAME)

    log(f"Resolved request queue URL: {request_queue_url}")
    log(f"Resolved response queue URL: {response_queue_url}")
    log("Worker started.")

    while running:
        try:
            response = sqs.receive_message(
                QueueUrl=request_queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=POLL_WAIT_SECONDS,
            )

            messages = response.get("Messages", [])
            if not messages:
                continue

            for message in messages:
                try:
                    process_request(message, request_queue_url, response_queue_url)
                except Exception as e:
                    log(f"Failed to process message: {e}")

        except (BotoCoreError, ClientError, json.JSONDecodeError, Exception) as e:
            log(f"Worker loop error: {e}")
            time.sleep(ERROR_SLEEP_SECONDS)

    log("Worker stopped.")


if __name__ == "__main__":
    main()
