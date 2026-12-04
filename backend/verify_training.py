import asyncio
import os
import time
import json
import urllib.request
import urllib.parse
from sqlalchemy import select, update
from app.database import AsyncSessionLocal
from app.models.user import User
from app.models.dataset import Dataset
from app.core.security import hash_password

async def setup_user_and_db():
    async with AsyncSessionLocal() as db:
        res = await db.execute(select(User).filter_by(email="test_eventloop@example.com"))
        user = res.scalars().first()
        if not user:
            user = User(
                email="test_eventloop@example.com",
                hashed_password=hash_password("testpass"),
                name="Test EventLoop",
                is_active=True
            )
            db.add(user)
            await db.commit()
            await db.refresh(user)
        else:
            user.hashed_password = hash_password("testpass")
            await db.commit()
            
        res = await db.execute(select(Dataset).filter_by(status="completed").limit(1))
        dataset = res.scalars().first()
        if not dataset:
            print("No completed datasets found")
            return None
            
        dataset.user_id = user.id
        await db.commit()
        return dataset.uuid

def make_request(method, url, data=None, headers=None):
    if data and method == "POST" and not headers:
        # form encoded
        data = urllib.parse.urlencode(data).encode()
    elif data:
        data = json.dumps(data).encode()
        headers = headers or {}
        headers["Content-Type"] = "application/json"
    
    headers = headers or {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

def main():
    dataset_uuid = asyncio.run(setup_user_and_db())
    if not dataset_uuid:
        return
        
    print(f"Using dataset {dataset_uuid}")

    # Login
    status, resp = make_request("POST", "http://127.0.0.1:8000/api/v1/auth/login", data={"username": "test_eventloop@example.com", "password": "testpass"})
    if status != 200:
        print("Login failed", resp)
        return
    token = resp["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Trigger training
    status, resp = make_request("POST", f"http://127.0.0.1:8000/api/v1/datasets/{dataset_uuid}/models/train", headers=headers)
    print("POST /train:", status)
    if status != 202:
        print("Train failed", resp)
        return
        
    # Poll status
    for _ in range(15):
        status, data = make_request("GET", f"http://127.0.0.1:8000/api/v1/datasets/{dataset_uuid}/models/status", headers=headers)
        print(f"Status: {data['status']}")
        for m in data.get("trained_models", []):
            metrics = m.get("metrics") or {}
            print(f"  - {m['algorithm']}: {m['status']} (MAPE: {metrics.get('MAPE') if 'MAPE' in metrics else 'N/A'}, RMSE: {metrics.get('RMSE', 'N/A')})")
        if data["status"] in ["COMPLETED", "FAILED"]:
            break
        time.sleep(2)

if __name__ == "__main__":
    main()
