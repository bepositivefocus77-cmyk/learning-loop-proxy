@"
# Learning Loop Proxy (`information_paradox`)

Vendor-independent FastAPI middleware for LLM interaction capture, vector-indexed RAG correction reuse, and consent-boundary enforcement.

## Repository Structure
- `learning_loop_proxy_min.py` / `learning_loop_proxy_auth.py` – Core FastAPI proxy middleware with consent-boundary enforcement
- `embed_to_pinecone.py` – Vector indexing pipeline for RAG correction reuse
- `capability_proof_suite.py` – Automated verification suite for proxy capabilities
- `smb_dashboard.py` – Streamlit interface for inspecting interaction logs and metrics
- `export_data.py` & `migrate_to_new_vendor.py` – Data export and cross-vendor migration utilities

## Setup & Execution

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1