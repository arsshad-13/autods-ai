import requests
import time

BASE_URL = "http://localhost:8000/api/v1"

print("1. Getting datasets...")
r = requests.get(f"{BASE_URL}/datasets/")
if r.status_code != 200:
    print("Failed to get datasets:", r.text)
    exit(1)

datasets = r.json()
if not datasets:
    print("No datasets found!")
    exit(1)

dataset_id = datasets[0]['id']
print(f"Using dataset_id: {dataset_id}")

print("2. Starting training...")
r = requests.post(f"{BASE_URL}/datasets/{dataset_id}/models/train")
print(f"Status Code: {r.status_code}")
print(f"Response: {r.json()}")

print("3. Polling status...")
for _ in range(20):
    time.sleep(2)
    r = requests.get(f"{BASE_URL}/datasets/{dataset_id}/models/status")
    if r.status_code == 200:
        models = r.json()
        print(f"Found {len(models)} model records.")
        if len(models) > 0:
            status = models[0]['status']
            print(f"Current Status of first model: {status}")
            if status == "COMPLETED" or status == "FAILED":
                print("Final models:")
                for m in models:
                    print(f" - {m.get('algorithm_name')}: {m.get('status')} | RMSE: {m.get('metrics', {}).get('rmse')} | Best: {m.get('is_best')}")
                break
    else:
        print("Failed to get status:", r.text)
