# Deploying MARL Lab

## Recommended target: Streamlit Community Cloud (free)

Streamlit Community Cloud can deploy directly from a **private** GitHub
repository after you authorize the Streamlit GitHub App for that repo — the
repository does **not** need to be made public.

### Manual steps (require your Streamlit account)

1. Push this branch (`feature/marl-lab-visualizer`) to GitHub, or merge it
   into the branch you want to deploy from.
2. Go to <https://share.streamlit.io/> and sign in with GitHub.
3. *New app* → select `abdulr2005/Game-Theoretic-MARL` → authorize Streamlit
   for the private repo if prompted.
4. Set:
   - **Repository:** `abdulr2005/Game-Theoretic-MARL`
   - **Branch:** `feature/marl-lab-visualizer` (or `develop` after merge)
   - **Main file path:** `apps/marl_lab/streamlit_app.py`
   - **Python version:** 3.10 or 3.11
   - **Python dependencies file:** Streamlit Cloud installs from dependency
     files at the repo root; `streamlit` and `plotly` have been added to the
     root `requirements.txt` for this reason (the app's own
     `apps/marl_lab/requirements.txt` documents the minimal set).
5. Deploy. The app needs no secrets or environment variables.

### Limitations on hosted deploys

- **Repository size / LFS.** The Main raw log is a 45 MB zip inside the repo
  (regular blob — downloads fine). The *Pilot* raw CSV
  (`results/raw/pilot_full_20261129_233842.csv`) is stored via **Git LFS**;
  Streamlit Cloud does not run `git lfs pull`, so pilot round-level replay
  will show the "LFS pointer" warning while episode-level metrics still work.
  Main-experiment replay (the primary dataset) is unaffected.
- **Round-level scan cost.** Loading one run's 50k round records streams the
  792 MB CSV member (~15–30 s). It is cached per session afterwards.
- **Cold start.** First load parses the 15 MB `episode_metrics.csv`
  (~1–2 s, cached afterwards).

## Alternative: Render (free web service)

`render.yaml` blueprint:

```yaml
services:
  - type: web
    name: marl-lab
    runtime: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run apps/marl_lab/streamlit_app.py --server.port $PORT --server.headless true
    envVars:
      - key: PYTHON_VERSION
        value: 3.10.8
```

Same private-repo authorization caveat applies (Render requires the repo to be
connected via the Render GitHub App, which supports private repos).

## Local production-style check

```bash
streamlit run apps/marl_lab/streamlit_app.py --server.headless true --server.port 8501
curl http://localhost:8501/healthz   # Streamlit health endpoint
```

## What was verified

- `streamlit run` starts cleanly; all four tabs render without exceptions
  (checked via Streamlit's AppTest harness, including "Run 10 ep" live
  training and "Load training round records" replay).
- No secrets, credentials, or environment variables are required.
