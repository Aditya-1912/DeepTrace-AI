# Serving and deployment

## Cloud workspace

Run the following commands on a hosted Linux x86-64 environment with Python 3.12. The requirements pin CPU PyTorch wheels. Keep Colab on its separate installation path.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Check the health URL at `http://127.0.0.1:8501/_stcore/health` from the same machine. This workspace has no configured HTTP preview portal. To obtain an owner-only link, use **Edit Environment → HTTP Previews**, add 8501 and choose **Apply to this chat**. A one-off server may need restarting after sleep.

## Load a trusted research run

Extract your private research ZIP in protected runtime storage. Set `DEEPTRACE_RUN` to its root and restart the server. The root must contain `checkpoints/detector.pt`, `results/provenance.json`, the validation, test, robustness and errors CSVs and their plots. The app checks the run ID and fixture status. Without results, inference and evaluation availability are separate. The loader uses weights-only CPU deserialization. Treat all model and results files as trusted operator inputs. Never accept a checkpoint upload from a visitor.

## Streamlit Community Cloud target

Deployment was not authorized or performed. When authorized, connect the private GitHub repository in [Streamlit Community Cloud](https://share.streamlit.io/), select the reviewed branch, choose app.py, configure Python 3.12, restrict viewers and verify the free tier. Review [Streamlit's deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud) for current private-repository permissions and resource limits.

The source-only deployment supports previews and displays the unavailable-model notice. A successful research notebook produces a separate `exports/serving.zip` and `serving.sha256`. This smaller package contains the detector, run metadata, aggregate tables and performance figures. It omits training states, source manifests, face illustrations and per-image results. Inspect it and confirm redistribution rights before hosting.

For an ephemeral deployment, place only the approved serving archive on a trusted private host with a direct HTTPS download. Configure two top-level secrets in Streamlit, `DEEPTRACE_ARTIFACT_URL` for the private URL and `DEEPTRACE_ARTIFACT_SHA256` for the 64-character lowercase digest from the trusted run. Leave `DEEPTRACE_RUN` unset. A local path takes precedence. Store signed URLs only in the secret store and renew them when they expire. No redirect is followed. The app enforces a 64 MiB cap on both downloaded and expanded data, checks the checksum and accepts only the expected file list. A verification failure disables scoring.

Never commit Drive exports, input images, secrets or private example crops. Do not share a service until privacy, file retention, resource limits and model rights have been reviewed. The hosted download has only been tested with an in-process response fixture.

## Acceptance checks

Open all six views. Verify bad inputs produce no score. Check a permitted image and a supported short clip, compare selected frame scores against the same CPU checkpoint, download a JSON report and verify that the run ID and threshold match the research run. Check that restarting without the artifact disables scoring. Confirm that upload contents cannot appear in another session.
