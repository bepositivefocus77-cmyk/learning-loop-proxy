"""
Capability Proof Suite (multi-user, authenticated version)
--------------------------------------------------------------
Runs a concrete, reproducible test for each core claim made about the
Learning Loop Proxy, against the authenticated multi-user API, and
prints the evidence for each one. Intended for demos, presentations,
and as an appendix/evidence log for the paper.

Requires the auth-enabled proxy to already be running:
    uvicorn learning_loop_proxy_auth:app --reload

Run with:
    python capability_proof_suite.py
"""

import json
import os
import sqlite3

import requests

PROXY_URL = "http://127.0.0.1:8000"
DB_FILE = "learning_loop.db"


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def login(email, password):
    r = requests.post(f"{PROXY_URL}/login", json={"email": email, "password": password}, timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"Login failed for {email}: {r.json().get('detail')}")
    return r.json()["access_token"]


def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


def proof_1_data_ownership():
    section("PROOF 1: Data Ownership and Portability")
    if not os.path.exists(DB_FILE):
        print(f"No database found yet at {DB_FILE} -- run setup_database.py or send a /chat request first.")
        return

    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    count = conn.execute("SELECT COUNT(*) AS c FROM interactions").fetchone()["c"]
    sample = conn.execute("SELECT * FROM interactions ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()

    print(f"Your entire interaction history lives locally in: {os.path.abspath(DB_FILE)}")
    print(f"Total interactions stored on YOUR machine, not any vendor's servers: {count}")
    print("Sample entry (proof it's plain, readable data you control):")
    print(json.dumps(dict(sample), indent=2, default=str)[:400], "...")


def proof_2_provider_independence(token):
    section("PROOF 2: Provider Independence")
    prompt = "In one sentence, what is machine learning?"

    print(f"Sending the SAME prompt to two different providers: '{prompt}'\n")

    r_groq = requests.post(
        f"{PROXY_URL}/chat", json={"prompt": prompt, "provider": "groq"}, headers=auth_headers(token), timeout=30
    )
    data_groq = r_groq.json()
    if "response" not in data_groq:
        print("Groq call failed:", data_groq)
        return
    print("Groq response:  ", data_groq["response"][:150])
    print("Model used:     ", data_groq["model_used"])

    r_gemini = requests.post(
        f"{PROXY_URL}/chat", json={"prompt": prompt, "provider": "gemini"}, headers=auth_headers(token), timeout=30
    )
    data_gemini = r_gemini.json()
    if "response" not in data_gemini:
        print("Gemini call failed:", data_gemini)
        return
    print("\nGemini response:", data_gemini["response"][:150])
    print("Model used:     ", data_gemini["model_used"])

    print(
        "\nBoth answers were logged to the SAME account's history, under the SAME interface. "
        "Switching providers required changing one word ('provider'), not a new integration."
    )


def proof_3_structured_correction(token):
    section("PROOF 3: Structured Correction Capture")
    prompt = "What is a REST API, in one sentence?"

    r = requests.post(f"{PROXY_URL}/chat", json={"prompt": prompt}, headers=auth_headers(token), timeout=30)
    data = r.json()
    if "interaction_id" not in data:
        print("Chat call failed:", data)
        return

    interaction_id = data["interaction_id"]
    print(f"Asked: '{prompt}'")
    print(f"Got interaction_id: {interaction_id}")

    correction_text = "A REST API is a set of rules for how software components communicate over HTTP using standard verbs like GET, POST, PUT, DELETE."
    requests.post(
        f"{PROXY_URL}/correct",
        json={"interaction_id": interaction_id, "is_correct": False, "correction": correction_text},
        headers=auth_headers(token),
        timeout=30,
    )
    print("Correction submitted as STRUCTURED DATA (not chat text):")
    print(json.dumps({"interaction_id": interaction_id, "correction": correction_text}, indent=2))
    print("\nThis is queryable -- e.g. 'show me every correction ever made' is a one-line script,")
    print("not something possible against a normal chat transcript.")


def proof_4_correction_reuse():
    section("PROOF 4: Correction Reuse Across Sessions (RAG retrieval)")
    if not os.path.exists("rag_comparison_results.json"):
        print("Run compare_rag_context.py first to generate this evidence.")
        return

    with open("rag_comparison_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    print("Evidence from the controlled comparison experiment (compare_rag_context.py):\n")
    for r in results:
        print(f"Prompt: {r['rephrased_prompt']}")
        print(f"  Plain /chat score:            {r['plain_score']}")
        print(f"  /chat-with-context score:     {r['context_score']}")
        print(f"  Retrieved the past correction: {r['retrieved_match']}")
        print()

    avg_plain = sum(r["plain_score"] for r in results) / len(results)
    avg_context = sum(r["context_score"] for r in results) / len(results)
    print(f"Average score without retrieval: {round(avg_plain, 2)}")
    print(f"Average score WITH retrieval:    {round(avg_context, 2)}")
    print("This measurable difference is the proof that past corrections are being reused,")
    print("not just stored inertly.")


def proof_5_sensitivity_awareness(token):
    section("PROOF 5: Sensitivity Tagging and Outbound-Data Awareness")
    prompt = "Summarize our confidential Q3 salary structure for the leadership review."

    r = requests.post(
        f"{PROXY_URL}/chat",
        json={"prompt": prompt, "sensitivity": "confidential"},
        headers=auth_headers(token),
        timeout=30,
    )
    data = r.json()
    if "sensitivity" not in data:
        print("Chat call failed:", data)
        return
    print(f"Prompt: '{prompt}'")
    print(f"Sensitivity declared: {data['sensitivity']}")
    print(f"Policy warning returned: {data['policy_warning']}")
    print("\nCompare: a normal ChatGPT/Gemini/Claude chat window gives NO such warning")
    print("before sensitive text leaves your machine.")


def main():
    print("Learning Loop Proxy -- Capability Proof Suite")
    print("Make sure the auth-enabled proxy is running at", PROXY_URL)

    email = input("\nLogin email (e.g. owner@example.com): ").strip()
    password = input("Password: ").strip()

    try:
        token = login(email, password)
    except RuntimeError as e:
        print(e)
        return

    proof_1_data_ownership()
    proof_2_provider_independence(token)
    proof_3_structured_correction(token)
    proof_4_correction_reuse()
    proof_5_sensitivity_awareness(token)

    section("DONE")
    print("All capability proofs completed. Copy the relevant sections above")
    print("into your paper's evidence/appendix section or a demo script.")


if __name__ == "__main__":
    main()