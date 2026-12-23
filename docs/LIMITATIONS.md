# Limits and responsible use

| Risk | Consequence and response |
|---|---|
| Data audit | The Colab export contains aggregate evaluation results. The dataset CDN returned HTTP 403 in the CPU workspace. Inspect the private manifests and exclusions before reporting exact training counts or split isolation. |
| False positives | At the saved decision threshold, 87 of 315 original images were flagged. Blur increased this count to 193. Avoid using the classifier to establish authenticity. |
| Identity ambiguity | Filenames may miss repeated people, including swap donors. Verify independent identities or obtain authoritative subject metadata before claiming person-level generalization. |
| Single manipulation family | A detector can learn the renderer or JPEG history. Compare independent generators and platforms before broader use. |
| Detection bias | Haar detection favors frontal, well-lit faces. Evaluate missed faces and exclusions by condition. The largest detected face may be the wrong subject. |
| Data shortcuts | Logos, frame borders, source resolution and compression can correlate with labels. Review the EDA proxies and example crops. A heatmap alone cannot rule out shortcuts. |
| Calibration drift | Validation calibration assumes similar prevalence and capture conditions. A score of 0.8 is not an 80% forensic certainty. |
| Sampled video | Sparse sampling can miss a brief manipulation. Mean pooling can dilute it. Frame scores share content, and the image threshold has no independent video calibration. |
| Privacy and safety | Faces and exported examples are sensitive. Keep research exports private. The app uses a temporary video file and Streamlit session memory. Hosting infrastructure may retain operational logs or session data. |
| Recovery and compute | The user ran Colab with a T4. Live Drive recovery, a forced GPU interruption and Kaggle execution remain untested. Volatile runtime data may need another download. Checkpoint recovery depends on storage consistency and a matching run ID. |

The prototype does not establish provenance, authorship or intent. Corroborate with original sources, chain of custody, trusted provenance records and human review. Avoid high-stakes automated decisions.
