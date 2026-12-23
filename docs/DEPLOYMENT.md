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

## Load the private package

Extract the outer project ZIP. From the directory containing `app.py`, the layout should be as follows.

```text
DeepTrace-AI/
  app.py
  private/
    serving.zip
    serving.sha256
```

The private package includes both files. With a source-only checkout, copy them from a trusted export into the ignored `private/` directory. Keep the checksum outside the serving ZIP. Never commit that directory or upload the outer private package to GitHub. No Drive connection or model download is needed for local inference once dependencies are installed.

At startup, the app checks the local archive against the companion SHA-256, limits expanded size and accepts only the 12 expected members. It extracts to process-local temporary storage. The checkpoint loader uses weights-only CPU deserialization. An invalid bundle disables scoring. Keep both files protected because a checksum supplied by an untrusted party cannot establish who created a model.

For the integrated run, open **Model Performance** and check the run ID `dff-1edfb4ccdddc1cf6`, 630 held-out images, 81.43% accuracy and the 32.85% threshold. Keep reports and operational data private.

## Other artifact sources

The app checks these options in order.

1. **Extracted directory.** Set `DEEPTRACE_RUN` to a trusted private run directory containing `checkpoints/detector.pt`, `results/provenance.json`, the four evaluation CSVs and corresponding figures. This path skips ZIP verification. The operator must verify the files beforehand.
2. **Private HTTPS download.** Set the two variables described below. Do not accept a visitor-supplied URL or model.
3. **Local private package.** Place the two verified files in `private/`.
4. **Project directory.** The app checks for a trusted extracted run directly in the project. Without a checkpoint it offers previews.

Restart Streamlit after switching artifact sources.

## Streamlit Community Cloud target

This project has been tested in the workspace only. If approved for hosting, connect the private GitHub repository in [Streamlit Community Cloud](https://share.streamlit.io/), select the reviewed branch, choose app.py, configure Python 3.12, restrict viewers and verify the free tier. Review [Streamlit's deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud) for current private-repository permissions and resource limits.

The source-only deployment supports previews and displays the unavailable-model notice. A successful research notebook produces a separate `exports/serving.zip` and `serving.sha256`. This smaller package contains the detector, run metadata, aggregate tables and performance figures. It omits training states, source manifests, face illustrations and per-image results. Inspect it and confirm redistribution rights before hosting.

For an ephemeral deployment, place only the approved serving archive on a trusted private host with a direct HTTPS download. Configure two top-level secrets in Streamlit, `DEEPTRACE_ARTIFACT_URL` for the private URL and `DEEPTRACE_ARTIFACT_SHA256` for the 64-character lowercase digest from the trusted run. Leave `DEEPTRACE_RUN` unset. An explicit DEEPTRACE_RUN directory takes precedence. Store signed URLs only in the secret store and renew them when they expire. No redirect is followed. The app enforces a 64 MiB cap on both downloaded and expanded data, checks the checksum and accepts only the expected file list. A verification failure disables scoring.

Never commit Drive exports, input images, secrets or private example crops. Do not share a service until privacy, file retention, resource limits and model rights have been reviewed. The hosted download has only been tested with an in-process response fixture.

## Acceptance checks

With development dependencies and Chromium installed, run `python -m scripts.check_trained_app` against the private app on port 8501. The check uploads a Matplotlib sample photo and a repeated-frame MP4 to loopback, compares both JSON reports against direct inference and exercises the four evaluation tabs. Use `python scripts/browser_check.py` for the source-only app.

Open all six views. Verify bad inputs produce no score. Check a permitted image and a supported short clip, compare selected frame scores against the same CPU checkpoint, download a JSON report and verify that the run ID and threshold match the research run. Check that restarting without the artifact disables scoring. Confirm that upload contents cannot appear in another session.
