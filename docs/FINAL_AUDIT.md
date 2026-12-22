# Final engineering audit

**Readiness — FUNCTIONAL WITH DOCUMENTED LIMITATIONS**

The software and test workflow are operational. Accuracy on authentic and manipulated faces and deployment readiness remain unestablished. This review used direct source inspection, an isolated reinstall, automated tests, a second kernel, scripted browser checks and comparisons of independently produced checkpoint tensors.

## Evidence

| Area | Verified behavior | Residual uncertainty |
|---|---|---|
| Clean installation | Created two Python 3.12.14 virtual environments. Installed requirements-dev.txt, ran pip check, Ruff lint and formatting checks. | Linux x86-64 CPU wheels tested. Colab packages, CUDA and Community Cloud builds were not tested. |
| Dataset | Queried the authors’ API, card and tree. Both pinned resolve responses matched expected size and LFS digest. Mock archives covered safe extraction, pairing, CRC, cross-class duplicate rejection and resumption. | Both downloads redirect to us.aws.cdn.hf.co, denied by the Cloud network with HTTP 403. Archive contents, pairing yield, license scope, demographics and detection coverage remain unknown. |
| Splitting | Tested transitive links across sources, video, related IDs, identities, donor identities, file and crop hashes. Verified approximate duplicate search and official split rejection on conflicts. | A missing donor or a transformed copy can escape these checks. No subject-disjoint research benchmark exists yet. |
| Inputs | Tested corrupt files, size limits, EXIF, alpha, grayscale, normalization, a public sample photo and blank images. An actual detected crop matched the evaluation loader tensor. | Profiles, poor illumination, adversarial inputs and detector fairness need dedicated evaluation. |
| Model and training | Both architectures produced one logit. Gradient and parameter updates were finite. Checked trainable counts and fixed BatchNorm. Downloaded ImageNet weights in a fresh cache and verified the full SHA-256. | The only training inputs were software fixtures. Live GPU memory recovery and AMP remain unverified. An exception-injection test verified batch reduction. |
| Recovery | Interrupted a CNN run, restored the optimizer and scheduler and compared every final model tensor and history record. Completed stages left the last snapshot unchanged. | Drive mount, synchronized writes, eviction and concurrent writers were not tested. |
| Evaluation | Code selects by validation performance and fits temperature and threshold before held-out scoring. Tests verified decision ties and confusion-derived metrics. The smoke path generated curves, reports and all 14 perturbations. | No measured detection rate, reliability, cross-domain generalization or degradation claim is justified. |
| Grad-CAM | Verified both target signs, finite 224×224 outputs, frozen-feature gradients and hook removal after success and failure. | Influential regions may represent shortcuts. No face-forgery explanation was validated. |
| Notebook | Validated 25 numbered sections and all embedded sources. Ran 24 code cells in a fresh CPU kernel and checked all 47 ZIP members. Repeated a loader check with two spawned workers in a notebook kernel. | Neither live Colab nor Kaggle was accessible. CPU mode intentionally avoids Drive and research acquisition. |
| Serving | Streamlit launched on port 8501. AppTest exercised unavailable, corrupted and isolated model-double paths, reports, frame selection, dynamic tables and run mismatch. Playwright exercised all six views, three widths, file uploads and sampling. | Chromium used local hosting with no research detector. The optional HTTPS bundle path used a test response. No public deployment occurred. |
| Privacy | Only trusted operator checkpoints load with weights-only deserialization. Uploads are bounded. Temporary clips use a scoped directory. Serving bundles allow only the detector and aggregate artifacts. No research media, token, checkpoint or runtime export is tracked. | Operators must review rights, hosting logs, retention, access control and malicious-input isolation before any public service. |

## Regression results

- **45 tests passed** in the development environment and again in a clean virtual environment. Both final pytest runs completed without warnings.
- The standalone experiment and notebook produced the same fixture run ID, `smoke-24c2a9f284c52c20`. All tensors in each of the three best checkpoints were exactly equal between the two runs.
- A [fixed-tensor CPU timing check](CPU_BENCHMARK.csv) measured median forward latency between 9.04 and 18.29 ms. These numbers contain no classification-quality information.
- Browser checks used widths of 390, 820 and 1,440 pixels. A broken image produced a warning, the permitted photo produced a selected crop and a 20-frame generated clip responded to a slider change from 12 to 13 samples.

## Changes made during review

The duplicate test initially reversed the search function’s pair order. The assertion now checks the exact later-index, earlier-index pair. Duplicate grouping also compares full-image and crop hashes across views. The data summary skips all-null JPEG columns. An OOM-adjusted batch size carries into later stages. The video reader checks container signatures and rejects invalid frame dimensions and durations. After a Python fork warning, the DataLoader switched to spawned workers and importable, lightweight row records. Both a notebook-kernel check and the regression suite passed with that change.

## Release decision

Keep the work on the local development branch for review. Do not use this project to make an authenticity determination. After permissions are confirmed, run the GPU notebook, inspect matched examples and exclusions, examine the independent test and robustness reports, and seek a separate dataset for external validation. Review dataset and model rights before sharing any artifact.
