# Running and Deploying MARL Lab

## Run locally

From the repository root:

```bash
pip install -r requirements.txt
streamlit run source/apps/marl_lab/streamlit_app.py
```

Then open http://localhost:8501.

Or from the app directory (picks up the bundled dark theme):

```bash
cd source/apps/marl_lab
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free)

Streamlit Community Cloud can deploy directly from a **private** GitHub repository after you authorize the Streamlit GitHub App for that repo — the repository does **not** need to be made public.

### Manual steps

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. *New app* → select your repo → authorize Streamlit for the repo if prompted.
4. Set:
   - **Repository:** `<your-username>/marl-lab-showcase`
   - **Branch:** `main`
   - **Main file path:** `source/apps/marl_lab/streamlit_app.py`
   - **Python version:** 3.10 or 3.11
   - **Python dependencies file:** `requirements.txt` (at the repo root)
5. Deploy. The app needs no secrets or environment variables.

### Alternative: Render (free web service)

`render.yaml` blueprint:

```yaml
services:
  - type: web
    name: marl-lab
    runtime: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run source/apps/marl_lab/streamlit_app.py --server.port $PORT --server.headless true
    envVars:
      - key: PYTHON_VERSION
        value: 3.10.8
```

### Local production-style check

```bash
streamlit run source/apps/marl_lab/streamlit_app.py --server.headless true --server.port 8501
curl http://localhost:8501/healthz   # Streamlit health endpoint
```

## What was verified

- `streamlit run` starts cleanly; all four tabs render without exceptions.
- No secrets, credentials, or environment variables are required.
