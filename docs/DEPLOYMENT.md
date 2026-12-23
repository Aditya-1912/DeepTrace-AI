# Serving and deployment

## Private Streamlit deployment

The GitHub release loader is included on `feature/private-release-loader`. Use that branch for an immediate test, or choose `main` once the change is merged. The original `model-v1` Git tag records the training source revision. Deploy the app from a branch with `dashboard/release.py`.

### 1. Attach the verified model to the release

Open [the model-v1 release](https://github.com/Aditya-1912/DeepTrace-AI/releases/tag/model-v1) in the private repository. If only the tag exists, [create a release](https://github.com/Aditya-1912/DeepTrace-AI/releases/new?tag=model-v1&title=DeepTrace%20AI%20model%20v1). Select the existing `model-v1` tag. Attach the verified **serving.zip** and wait for the upload to finish. Choose **Publish release**. A draft is unavailable to the read-only app token.

The app expects exactly 16,636,828 bytes with SHA-256 `e1d1a71f8641a76dcf77b7fa0f1df656f850335b7756f387b34ea34ec639a2ff`. Keep the archive intact. The GitHub source ZIP, full project ZIP and full training archive are different files. The loader pins the checksum in source, so a separate checksum upload is unnecessary. Keep the repository private. Any reader of the repository can access the release assets, including the weights. Review and remove private assets before a change in repository visibility.

### 2. Configure a read-only token

In GitHub, [create a fine-grained personal access token](https://github.com/settings/personal-access-tokens/new). Name it `DeepTrace Streamlit` and choose an expiration. Set the resource owner to `Aditya-1912`. Under **Repository access**, choose **Only select repositories** and select **DeepTrace-AI**. Under **Repository permissions**, set **Contents** to **Read-only**. GitHub adds mandatory metadata access. No write access is required. Copy the token directly to Streamlit Secrets and keep it out of Git, screenshots, issue comments, logs and chat.

### 3. Start Streamlit

1. Open [Streamlit Community Cloud](https://share.streamlit.io/). Use the private repository `Aditya-1912/DeepTrace-AI`, the branch chosen above and entry point `app.py`. Confirm that viewer access is restricted.
2. Under **Advanced settings**, choose Python **3.12**. Paste the single top-level line below in **Secrets**, replacing the placeholder inside the quotes. Leave `DEEPTRACE_RUN` and `DEEPTRACE_ARTIFACT_URL` unset.

```toml
DEEPTRACE_GITHUB_TOKEN = "replace-with-the-fine-grained-token"
```

3. Save the settings and deploy. For an existing deployment use **Settings → Secrets** and reboot. The host downloads the bundle once per cached resource and verifies it before loading the model on CPU. No Drive mount, training session or GPU is needed.
4. Check **Research model loaded** on Home and run `dff-1edfb4ccdddc1cf6` with 630 test images on **Model Performance**. Check one authorized image and its JSON report.

### Troubleshooting

| Symptom | Check |
|---|---|
| Model unavailable without a GitHub warning | Confirm the branch contains `dashboard/release.py` and the secret is spelled exactly as shown, outside any TOML section. |
| Access failure | Confirm token expiration, repository selection and Contents read permission. GitHub can report 404 for an inaccessible private release. |
| Missing release asset | Check that the release is published under the exact tag and the attachment is named `serving.zip`. A tag alone contains no model. |
| Verification failed | Check the ZIP size and SHA-256. Restore the verified file without recompressing it. |
| Token rotated | Replace the secret and reboot the app to clear the cached resource. Revoke unused credentials. |

The app contacts GitHub's fixed release endpoint with the token. For a signed redirect, it accepts only approved GitHub HTTPS hosts, drops the authorization header and checks the downloaded bytes against the pinned digest. It also checks the exact list of 12 archive members before extraction. A failed check disables scoring. Streamlit Secrets is server-side storage. Keep access to the deployed branch restricted to trusted maintainers, who can change code running with those secrets.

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
3. **Private GitHub release.** Set only `DEEPTRACE_GITHUB_TOKEN` in Streamlit Secrets as described above.
4. **Local private package.** Place the two verified files in `private/`.
5. **Project directory.** The app checks for a trusted extracted run directly in the project. Without a checkpoint it offers previews.

Restart Streamlit after switching artifact sources.

## Alternative direct HTTPS host

A source-only deployment supports previews and displays the unavailable-model notice. A successful research notebook produces a separate `exports/serving.zip` and `serving.sha256`. This smaller package contains the detector, run metadata, aggregate tables and performance figures. It omits training states, source manifests, face illustrations and per-image results. Inspect it and confirm redistribution rights before hosting.

For an ephemeral deployment, place only the approved serving archive on a trusted private host with a direct HTTPS download. Configure two top-level secrets in Streamlit, `DEEPTRACE_ARTIFACT_URL` for the private URL and `DEEPTRACE_ARTIFACT_SHA256` for the 64-character lowercase digest from the trusted run. Leave `DEEPTRACE_RUN` unset. An explicit DEEPTRACE_RUN directory takes precedence. Store signed URLs only in the secret store and renew them when they expire. This alternative direct URL mode rejects redirects. The app enforces a 64 MiB cap on both downloaded and expanded data, checks the checksum and accepts only the expected file list. A verification failure disables scoring.

Never commit Drive exports, input images, secrets or private example crops. Do not share a service until privacy, file retention, resource limits and model rights have been reviewed. The hosted download has only been tested with an in-process response fixture.

## Acceptance checks

With development dependencies and Chromium installed, run `python -m scripts.check_trained_app` against the private app on port 8501. The check uploads a Matplotlib sample photo and a repeated-frame MP4 to loopback, compares both JSON reports against direct inference and exercises the four evaluation tabs. Use `python scripts/browser_check.py` for the source-only app.

Open all six views. Verify bad inputs produce no score. Check a permitted image and a supported short clip, compare selected frame scores against the same CPU checkpoint, download a JSON report and verify that the run ID and threshold match the research run. Check that restarting without the artifact disables scoring. Confirm that upload contents cannot appear in another session.
