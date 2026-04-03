import json
import os
import threading
import time
import boto3
from flask import Flask, Response, request
app = Flask(__name__)
REGION = os.environ.get("AWS_REGION", "us-west-2")
REQUEST_QUEUE_NAME = os.environ.get("REQUEST_QUEUE_NAME", "1236956853-req-queue")
RESPONSE_QUEUE_NAME = os.environ.get("RESPONSE_QUEUE_NAME", "1236956853-resp-queue")
BUCKET_NAME = os.environ.get("BUCKET_NAME", "1236956853-in-bucket")
MAX_WAIT_SECONDS = int(os.environ.get("MAX_WAIT_SECONDS", "120"))
s3 = boto3.client("s3", region_name=REGION)
sqs = boto3.client("sqs", region_name=REGION)
pending = {}
pending_lock = threading.Lock()

def log(message: str) -> None:
    print(f"[server] {message}", flush=True)

def get_queue_url(queue_name: str) -> str:
    response = sqs.get_queue_url(QueueName=queue_name)
    return response["QueueUrl"]

REQUEST_QUEUE_URL = get_queue_url(REQUEST_QUEUE_NAME)
RESPONSE_QUEUE_URL = get_queue_url(RESPONSE_QUEUE_NAME)

def filename_without_ext(filename: str) -> str:
    return os.path.splitext(filename)[0]

def response_poller():
    log("response poller started")
    while True:
        try:
            response = sqs.receive_message(
                QueueUrl=RESPONSE_QUEUE_URL,
                MaxNumberOfMessages=10,
                WaitTimeSeconds=20,
            )
            for msg in response.get("Messages", []):
                try:
                    body = json.loads(msg["Body"])
                    filename = body.get("filename")
                    prediction = body.get("prediction")
                    matched = False
                    with pending_lock:
                        entry = pending.get(filename)
                        if entry is not None:
                            entry["prediction"] = prediction
                            entry["event"].set()
                            matched = True
                    if matched:
                        sqs.delete_message(
                            QueueUrl=RESPONSE_QUEUE_URL,
                            ReceiptHandle=msg["ReceiptHandle"],
                        )
                        log(f"matched response for {filename}: {prediction}")
                    else:
                        log(f"unmatched response received for {filename}, leaving message in queue")
                except Exception as e:
                    log(f"error handling response message: {e}")
        except Exception as e:
            log(f"poller error: {e}")
            time.sleep(1)

threading.Thread(target=response_poller, daemon=True).start()

@app.route("/", methods=["POST"])
def upload_file():
    if "inputFile" not in request.files:
        return Response("missing inputFile", status=400, mimetype="text/plain")
    file = request.files["inputFile"]
    if not file.filename or file.filename.strip() == "":
        return Response("empty filename", status=400, mimetype="text/plain")
    filename = os.path.basename(file.filename.strip())
    entry = {
        "event": threading.Event(),
        "prediction": None,
    }
    with pending_lock:
        pending[filename] = entry
    try:
        log(f"received request for {filename}")
        s3.upload_fileobj(file, BUCKET_NAME, filename)
        log(f"uploaded {filename} to s3://{BUCKET_NAME}/{filename}")
        sqs.send_message(
            QueueUrl=REQUEST_QUEUE_URL,
            MessageBody=json.dumps({"filename": filename}),
        )
        log(f"sent request message for {filename}")
        triggered = entry["event"].wait(timeout=MAX_WAIT_SECONDS)
        if not triggered:
            log(f"timeout waiting for prediction for {filename}")
            return Response("timeout waiting for prediction", status=504, mimetype="text/plain")
        prediction = entry["prediction"]
        if prediction is None:
            log(f"prediction missing for {filename}")
            return Response("prediction missing", status=500, mimetype="text/plain")
        output = f"{filename_without_ext(filename)}:{prediction}"
        log(f"returning response: {output}")
        return Response(output, status=200, mimetype="text/plain")
    except Exception as e:
        log(f"request handling error for {filename}: {e}")
        return Response("internal server error", status=500, mimetype="text/plain")
    finally:
        with pending_lock:
            pending.pop(filename, None)

if __name__ == "__main__":
    log(f"Starting web server in region {REGION}")
    log(f"Using request queue: {REQUEST_QUEUE_NAME}")
    log(f"Using response queue: {RESPONSE_QUEUE_NAME}")
    log(f"Using bucket: {BUCKET_NAME}")
    app.run(host="0.0.0.0", port=8000, threaded=True)
