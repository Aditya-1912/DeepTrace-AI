# Final engineering audit

**Readiness — FUNCTIONAL WITH DOCUMENTED LIMITATIONS**

The trained Colab model runs in Streamlit on CPU. The aggregate results support an image benchmark for one manipulation family. No independent evaluation of real videos or unseen generators has been completed. The private Git repository contains the inference model and aggregate figures. Input media and credentials are excluded.

## Provenance and integrity

- The submitted ZIP included an extra checksum file and changed ZIP platform metadata. The outer ZIP did not match the separately supplied SHA-256. Reconstructing the original 12 entries with their existing payloads and original ZIP conventions reproduced the trusted digest exactly. The uploaded files were preserved.
- Verified archive SHA-256 is `e1d1a71f8641a76dcf77b7fa0f1df656f850335b7756f387b34ea34ec639a2ff`. Detector SHA-256 is `1484776cbc2a84704f0f626f64812c867eb73276497285d8c32d9df0ed9f5c25`.
- Run `dff-1edfb4ccdddc1cf6` records a Tesla T4. The recorded combined source fingerprint `bcc9b27a392357372c6aa1fe82cf141197a5efd616e1158c162b55196582a0ef` matches the repository training modules. Changes to the Streamlit app and dashboard are separate from those modules.
- The 16,330,471-byte detector loaded with weights-only CPU deserialization and a strict state dictionary check. The selected stage, threshold, temperature and run ID agree with the validation table and metadata. The checkpoint is marked as a research model.

## Findings

The [experiment report](EXPERIMENTS.md) separates the comparison of three stages on 632 validation images from the evaluation of one model on 630 held-out images. The fine-tuned EfficientNet-B0 achieved 81.43% accuracy and a reported ROC-AUC of 0.904. A total of 87 originals were flagged and 30 edits were missed. With blur at radius 1.2, the number of false positives increased to 193.

The app checks the confusion-derived metrics, class totals, clean robustness reference, per-condition changes and aggregated errors. All 14 transformations and 11 error groups passed consistency checks. ROC-AUC, average precision and Brier scores came from the supplied tables. The serving export excludes individual scores, held-out faces, training logs and split manifests. Full metric recomputation, pairing coverage, training counts and independent leakage review require additional private run artifacts. The CPU host received HTTP 403 from the dataset CDN. The user completed the research run separately in Colab.

## Engineering evidence

| Area | Completed checks | Remaining limits |
|---|---|---|
| Installation | Linux x86-64, Python 3.12.14, CPU PyTorch 2.8.0 and torchvision 0.23.0. A fresh private clone passed dependency checks and **75 pytest tests**. Ruff lint and formatting checks passed. | No Community Cloud build or non-Linux installation tested. |
| Data handling | Fixture tests cover archive checks, pairing, duplicate grouping across images and crops, source links, identity links, corrupt uploads, orientation and normalization. | Missing swap donors and undetected faces may bias the benchmark. Source permissions need review before redistribution. |
| Training | CPU tests cover all stages, finite updates, fixed BatchNorm, simulated out-of-memory handling and exact replay after interruption. The research checkpoint and three validation rows came from the Colab run. | Live GPU interruption, Drive recovery and concurrent writers remain untested. |
| Notebook | The self-contained notebook passed validation. A fresh CPU kernel executed 24 code cells across 25 sections. The software run uses test patterns and a separate ID, `smoke-24c2a9f284c52c20`. | The CPU exercise checks reproducibility of the software. It cannot reproduce GPU performance. |
| Explanations | Grad-CAM for both classes produced finite, nonconstant 224 × 224 maps on a public sample and a decoded frame. Tests cover removal of temporary hooks. | Attribution can emphasize compression or background cues. It cannot establish edit boundaries. |
| Browser | Chromium exercised an image upload, a no-face image, MP4 sampling, frame selection, overlays and both downloadable reports. The image and all 12 sampled frame scores matched direct CPU inference within 0.00001. The four evaluation tabs and the measure selector worked. Layout checks used widths of 390, 820 and 1,440 pixels. | A repeated photograph was encoded into a 20-frame test clip. The check provides no video accuracy estimate. |
| Serving | Private ZIP verification, the 12-member allowlist, mismatched runs, altered measurements and invalid digests were tested. The GitHub release loader also passed a browser check using simulated GitHub responses, a dummy Streamlit secret and the verified ZIP. | The model-v1 tag is on GitHub. Live release access and Community Cloud deployment have not been verified. |

## Private clone verification

Cloning the private GitHub branch recovered all 12 serving files. The checksum manifest was verified before loading the detector. The clone passed the offline sample check and the browser checks with no private package, Drive mount or release token. The software test completed all three training stages on generated patterns. The original GPU experiment was not repeated.

The [pair notebook](../notebooks/DeepTrace-Get-Images.ipynb) restored 60 byte-identical images from local test archives built from the provided samples. The 40 held-out examples produced the same 40 decisions as the saved Colab predictions. There were 15 true negatives, 5 false positives, 1 false negative and 19 true positives. The [dataset source](DATASET.md) requires separate network access. The live publisher download was blocked in the test workspace.

Keep the model and full research archive private. Use the [deployment guide](DEPLOYMENT.md) for local startup and optional private hosting. Before broader use, review permissions and operational privacy, inspect the full split and exclusion manifests, and evaluate an independent dataset with the saved threshold. The prototype cannot establish authenticity.
