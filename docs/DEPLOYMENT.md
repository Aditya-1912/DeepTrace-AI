# Run and deploy DeepTrace AI

## Private Streamlit deployment

The private repository includes the trained model and its evaluation files. Streamlit needs permission to read the private repository. Once the code is checked out, the app reads the detector directly from disk.

1. In [Streamlit Community Cloud](https://share.streamlit.io/), connect the private repository `Aditya-1912/DeepTrace-AI`, choose **main** and set the entry point to **app.py**.
2. Select **Python 3.12** under advanced settings. Leave `DEEPTRACE_RUN` and `DEEPTRACE_ARTIFACT_URL` unset. The default configuration needs no application secrets, external ZIP, Drive mount or GPU.
3. Restrict viewer access and deploy. Look for **Research model loaded** on Home. On **Model Performance**, confirm run `dff-1edfb4ccdddc1cf6`, 630 test images, 81.43% accuracy and the 32.85% threshold.
4. Test an authorized image and its JSON report. A model score alone cannot establish authenticity.

An existing deployment may still track `feature/private-release-loader`. Updating GitHub's default branch does not change the branch that Streamlit watches. Confirm the deployment uses the new main revision before retiring any old release credentials. A deployment already on this version ignores the legacy GitHub token when the bundled model is present.

### Access and privacy

Anyone with repository read access can retrieve the weights. Keep this project private. Removing a file in a later commit leaves it in earlier Git history. Use a separate reviewed source-only repository for public sharing if the necessary permissions are in place. Never upload training archives, credentials or private photos.

## Local startup and recovery

Use the [fresh clone instructions](../README.md#run-from-a-fresh-clone). Once the dependencies are installed, run the checks below from the repository root.

```bash
python -m scripts.verify_model
python -m streamlit run app.py --server.port 8501
```

The verification command checks all 12 files using the pinned manifest digest. It loads the selected checkpoint on CPU, cross-checks the saved evaluation records and scores an included Matplotlib sample. The app checks file integrity before loading the detector with weights-only deserialization. The checkpoint and evaluation files belong to the same run.

| Symptom | How to recover |
|---|---|
| Scoring disabled after a verification error | Check `git status --short -- model`. Preserve local edits, then try a fresh clone of main and rerun the check. |
| Missing model or request for a token | Check that the checkout includes `model/checkpoints/detector.pt` and `model/SHA256SUMS`. Older branches and the historical model-v1 tag predate the bundled detector. |
| Wrong run or model | Check for an explicit `DEEPTRACE_RUN` or `DEEPTRACE_ARTIFACT_URL` override. Restart Streamlit after changing the configuration. |
| No frontal face detected | Use a clearer front-facing image. This message occurs before scoring. |
| No prior Drive folder or example ZIP | Use the [sample recovery notebook](../notebooks/DeepTrace-Get-Images.ipynb) or [direct dataset check](../README.md#recheck-the-20-test-pairs). |

## Optional model sources

The app checks sources in this order. Use trusted operator-provided files only. Never accept a model or download URL from an app visitor.

1. **Custom run directory** — Set `DEEPTRACE_RUN` to the root of a trusted extracted training run containing `checkpoints/detector.pt`, `results/` and `figures/`. This bypasses bundled file verification. Check the run independently first.
2. **Private HTTPS archive** — Set `DEEPTRACE_ARTIFACT_URL` and `DEEPTRACE_ARTIFACT_SHA256` to an approved direct download and its trusted SHA-256 digest. Keep private URLs in server secrets. The downloader rejects redirects and enforces a 64 MiB size limit.
3. **Default private clone** — The `model/` directory supplies the verified detector, provenance, four evaluation tables and six evaluation charts. A missing or corrupted member disables scoring.
4. **Legacy GitHub release** — If the entire `model/` directory is absent, the optional `DEEPTRACE_GITHUB_TOKEN` secret enables the [model-v1 release](https://github.com/Aditya-1912/DeepTrace-AI/releases/tag/model-v1). Use a repository-scoped, read-only Contents token. The loader requires the exact `serving.zip` asset of 16,636,828 bytes with SHA-256 `e1d1a71f8641a76dcf77b7fa0f1df656f850335b7756f387b34ea34ec639a2ff`. It drops authorization on allowed signed storage redirects. Keep credentials out of the repository.
5. **Legacy local package** — In a source-only copy, place a trusted `serving.zip` and its separate `serving.sha256` under ignored `private/`. Use the original export without recompressing it.
6. **Project root** — With no earlier source configured the app checks for an extracted checkpoint at the project root. Without a model it offers media previews.

The archive modes enforce the expected file list. A checksum verifies consistency with an expected value. Check the source of a new archive and checksum before using either.

## Acceptance checks

With development dependencies and Chromium installed, start the default app on port 8501. In another activated terminal run `python -m scripts.check_trained_app`. It uploads a Matplotlib sample and a repeated-frame MP4 to loopback, compares their reports with CPU inference, checks no-face handling and exercises all four evaluation tabs. Video scoring has no separate accuracy benchmark.
