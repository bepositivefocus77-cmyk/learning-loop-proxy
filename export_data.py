"""
Export Your Data
-------------------
Pulls your complete interaction history from the running proxy via the
authenticated /export endpoint, and saves it as a single, portable JSON
file that isn't tied to Groq, Gemini, Pinecone, or this specific app.

Run with (proxy must be running):
    python export_data.py
"""

import json

import requests

PROXY_URL = "http://127.0.0.1:8000"
OUTPUT_FILE = "my_exported_data.json"


def main():
    email = input("Email: ").strip()
    password = input("Password: ").strip()

    r = requests.post(f"{PROXY_URL}/login", json={"email": email, "password": password}, timeout=15)
    if r.status_code != 200:
        print("Login failed:", r.json().get("detail"))
        return

    token = r.json()["access_token"]

    r2 = requests.get(f"{PROXY_URL}/export", headers={"Authorization": f"Bearer {token}"}, timeout=30)
    if r2.status_code != 200:
        print("Export failed:", r2.json().get("detail"))
        return

    data = r2.json()
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Exported {data['count']} interactions to {OUTPUT_FILE}")
    print("This file is plain JSON -- readable by any tool, any vendor, any future system.")


if __name__ == "__main__":
    main()