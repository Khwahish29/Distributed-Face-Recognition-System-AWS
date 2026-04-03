import os
import time
import re
import boto3
REGION = os.environ.get("AWS_REGION", "us-west-2")
ASU_ID = os.environ.get("ASU_ID", "1236956853")
REQUEST_QUEUE = f"{ASU_ID}-req-queue"
RESPONSE_QUEUE = f"{ASU_ID}-resp-queue"
MAX_APP_INSTANCES = int(os.environ.get("MAX_APP_INSTANCES", "15"))
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "0.5"))
IDLE_SECONDS_BEFORE_STOP = float(os.environ.get("IDLE_SECONDS_BEFORE_STOP", "2.0"))
EMPTY_CHECKS_REQUIRED = int(os.environ.get("EMPTY_CHECKS_REQUIRED", "4"))
session = boto3.Session(region_name=REGION)
ec2 = session.client("ec2")
sqs = session.client("sqs")
request_queue_url = sqs.get_queue_url(QueueName=REQUEST_QUEUE)["QueueUrl"]
response_queue_url = sqs.get_queue_url(QueueName=RESPONSE_QUEUE)["QueueUrl"]
last_busy_time = time.time()
empty_streak = 0

def log(msg: str) -> None:
    print(f"[controller] {msg}", flush=True)

def extract_index(name: str) -> int:
    match = re.search(r"(\d+)$", name or "")
    return int(match.group(1)) if match else 10**9

def read_queue(queue_url: str) -> tuple[int, int]:
    attributes = sqs.get_queue_attributes(
        QueueUrl=queue_url,
        AttributeNames=[
            "ApproximateNumberOfMessages",
            "ApproximateNumberOfMessagesNotVisible",
        ],
    )["Attributes"]
    visible = int(attributes.get("ApproximateNumberOfMessages", "0"))
    inflight = int(attributes.get("ApproximateNumberOfMessagesNotVisible", "0"))
    return visible, inflight

def get_all_instances() -> list[dict]:
    paginator = ec2.get_paginator("describe_instances")
    instances = []
    for page in paginator.paginate(
        Filters=[
            {"Name": "tag:Name", "Values": ["app-tier-instance-*"]},
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]},
        ]
    ):
        for res in page["Reservations"]:
            for inst in res["Instances"]:
                name = ""
                for tag in inst.get("Tags", []):
                    if tag["Key"] == "Name":
                        name = tag["Value"]
                        break
                instances.append({
                    "id": inst["InstanceId"],
                    "name": name,
                    "state": inst["State"]["Name"],
                })
    instances.sort(key=lambda x: extract_index(x["name"]))
    return instances

def split_by_state(instances: list[dict]) -> tuple[list, list, list, list]:
    stopped, running, pending, stopping = [], [], [], []
    for item in instances:
        s = item["state"]
        if s == "stopped":
            stopped.append(item)
        elif s == "running":
            running.append(item)
        elif s == "pending":
            pending.append(item)
        elif s == "stopping":
            stopping.append(item)
    return stopped, running, pending, stopping

def start_batch(instances: list[dict]) -> None:
    if not instances:
        return
    ids = [x["id"] for x in instances]
    log(f"Starting instances: {ids}")
    ec2.start_instances(InstanceIds=ids)

def stop_batch(instances: list[dict]) -> None:
    if not instances:
        return
    ids = [x["id"] for x in instances]
    log(f"Stopping instances: {ids}")
    ec2.stop_instances(InstanceIds=ids)

def compute_load() -> tuple[int, int, int, int, int]:
    req_v, req_i = read_queue(request_queue_url)
    resp_v, resp_i = read_queue(response_queue_url)
    return req_v, req_i, resp_v, resp_i, (req_v + req_i + resp_v + resp_i)

def run_controller_cycle() -> None:
    global last_busy_time, empty_streak
    req_v, req_i, resp_v, resp_i, total = compute_load()
    instances = get_all_instances()
    stopped, running, pending, stopping = split_by_state(instances)
    active = len(running) + len(pending)
    if total > 0:
        last_busy_time = time.time()
        empty_streak = 0
        target = min(total, MAX_APP_INSTANCES)
    else:
        empty_streak += 1
        target = 0
    log(
        f"req(v={req_v},i={req_i}) "
        f"resp(v={resp_v},i={resp_i}) "
        f"load={total} "
        f"target={target} "
        f"running={len(running)} pending={len(pending)} "
        f"stopped={len(stopped)} stopping={len(stopping)} "
        f"empty_streak={empty_streak}"
    )
    if target > active:
        need = target - active
        start_batch(stopped[:need])
        return
    if total == 0:
        idle = (time.time() - last_busy_time) >= IDLE_SECONDS_BEFORE_STOP
        if empty_streak >= EMPTY_CHECKS_REQUIRED and idle and running:
            ordered = sorted(
                running,
                key=lambda x: extract_index(x["name"]),
                reverse=True,
            )
            stop_batch(ordered)

if __name__ == "__main__":
    log("autoscaling controller started")
    log(f"Request queue: {REQUEST_QUEUE}")
    log(f"Response queue: {RESPONSE_QUEUE}")
    while True:
        try:
            run_controller_cycle()
        except Exception as e:
            log(f"Controller error: {e}")

        time.sleep(POLL_SECONDS)
