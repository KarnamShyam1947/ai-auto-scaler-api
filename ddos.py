import requests
import concurrent.futures
import time

URL = "http://localhost:8080/api/v1/home/heavy"
THREADS = 25

def send_request():
    try:
        response = requests.get(URL, timeout=5)
        return response.status_code
    except Exception:
        return None

print(f"🚀 Starting load test with {THREADS} threads...")
counter = 0
start_time = time.time()

with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as executor:
    while True:
        futures = [executor.submit(send_request) for _ in range(THREADS)]
        for future in concurrent.futures.as_completed(futures):
            counter += 1
            if counter % 100 == 0:
                elapsed = time.time() - start_time
                rps = counter / elapsed
                print(f"Requests: {counter} | RPS: {rps:.2f}")
