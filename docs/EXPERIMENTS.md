# Experiments and evidence

## Executed here

The Cloud computer exposed three logical AMD EPYC CPUs under a two-core quota, 8 GiB usable memory and no CUDA. The development environment used Python 3.12.14, torch 2.8.0+cpu, torchvision 0.23.0+cpu and OpenCV 4.12.0. The official [EfficientNet-B0 weights](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) downloaded successfully. Their SHA-256 was `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`.

The end-to-end test used 15 paired geometric patterns, 30 total, with groups yielding 22 training, 4 validation and 4 test records. Test patterns bypass face detection and exercise the crop interface. A separate Matplotlib sample image tested actual face detection. It was never used to train a model.

| Stage | Trainable parameters | Best software-test checkpoint bytes | Epochs executed per smoke run |
|---|---:|---:|---:|
| CNN | 421,921 | 1,701,399 | 1 |
| Frozen ImageNet B0 | 1,281 | 16,330,279 | 1 |
| Selective fine-tuning | 1,122,865 | 16,330,279 | 1 |

The final notebook test executed 24 code cells and produced a 47-member archive with valid CRCs. A separate interruption test reran the second epoch of a two-epoch CNN experiment and compared state dictionaries with an uninterrupted control. The test required exact equality for every tensor and the history.

These numbers measure software behavior. There are **no real-data classification results**. Reporting a winning architecture, accuracy, calibration quality or robustness from the patterns would be misleading.

## CPU timing check

The [benchmark CSV](CPU_BENCHMARK.csv) records model-only latency. Run `python -m scripts.benchmark runs/<run-id>` after the smoke workflow. Two CPU threads, evaluation mode, one 1×3×224×224 zero tensor, ten warm-ups and 50 measured forward passes gave the following results on this machine.

| Stage | Median ms | 95th percentile ms |
|---|---:|---:|
| CNN | 9.04 | 22.75 |
| Frozen B0 | 18.29 | 21.97 |
| Fine-tuned B0 | 16.68 | 36.94 |

This measures computation on a fixed input. It excludes media decoding, detection, Grad-CAM and network overhead. The two B0 stages have the same inference architecture. Scheduling noise can change these numbers, so the small difference between their medians is not evidence that fine-tuning speeds up inference.

## Planned research run

1. Sample up to the configured 4,000 matched source pairs. Stop if the pinned data cannot supply them. Inspect format, dimensions, compression, edge indicators and detection coverage. Reject corrupt rows, contradictory exact duplicates and incomplete pairs.
2. Form groups and allocate about 70%, 15% and 15% of rows to training, validation and test. Resulting counts may vary with component size. No threshold or parameter optimization uses the test set.
3. Use seed 42, 224×224 RGB, batch size 16 and two loader workers. Apply ImageNet channel means 0.485, 0.456, 0.406 and standard deviations 0.229, 0.224, 0.225. Training alone uses horizontal flip, rotations up to 8°, brightness and contrast jitter up to 12%, occasional JPEG quality 75–96 and mild blur.
4. Optimize BCEWithLogitsLoss using AdamW with weight decay 0.0001 and positive-class weight equal to negatives divided by positives in the training split. Train CNN for up to 12 epochs at 0.001, frozen head for six at 0.001, and fine-tune for four at 0.00005. Reduce on a validation plateau and stop after three non-improving epochs. Use CUDA autocast and gradient scaling on GPU.
5. Restore each stage’s minimum validation loss. Choose temperature in [0.25, 8] to minimize validation log loss. Choose the decision threshold for maximum validation balanced accuracy, favoring proximity to 0.5 for ties. Compare by validation ROC-AUC, then balanced accuracy. Validation calibration and selection share data, so the validation table is optimistic.
6. Freeze the winner, temperature and threshold before the test pass. Analyze true positives, true negatives, false positives, false negatives and the nearest threshold example. Missing error categories are omitted. Avoid repeated test-driven development.
7. Compare the same face boxes after JPEG qualities 90, 70, 50, 30, resizing to 224, 160, 128, 96, blur radius 1.2, brightness and contrast factors 0.8 and 1.2, and seeded noise with standard deviation 5 in 8-bit space. Deltas are transformed minus clean in fraction units. Fixed crops isolate classification sensitivity. They do not measure detector failure.
8. Examine whether format or resolution predicts the label, whether corners dominate heatmaps and whether JPEG destroys separability. Such patterns motivate source-balanced replication. A difference alone cannot identify a causal shortcut.

## Outputs

| Directory | Evidence |
|---|---|
| manifests | Source inventory, exclusions and audited split with paths, hashes, crop boxes and metadata. |
| checkpoints | Best and latest training states by stage and the selected detector. |
| results | Validation, test, robustness and error tables in JSON, CSV and Markdown, classification reports, per-record predictions, dependency versions and run provenance. |
| figures | Distribution plots, training loss, confusion matrices, ROC and precision-recall curves, degradation and class-targeted heatmaps. |
| logs | Epoch losses, learning rates and effective batch sizes. |
| exports | Private archive with the five directories above. |

Each table uses manipulated as positive. Sensitivity is recall. Specificity is the fraction of original images correctly rejected as negative for manipulation. Balanced accuracy averages sensitivity and specificity. False-positive and false-negative rates describe different harms. Average precision summarizes the precision-recall curve. Brier score measures squared probability error. Per-image latency divides measured forward and output-transfer time by sample count. It includes first-batch overhead and excludes decoding and face detection. Checkpoint MB uses decimal megabytes.

## Independent evaluation

Use an authorized CSV with columns `path,label,source`. Labels must be 0 or 1. Paths are absolute or relative to the CSV. Add comparable identity, donor_identity, related_source or video identifiers when available. Keep known shared identifiers consistent. Supply a complete extracted research run, including its manifests.

```bash
python -m src.external /path/to/extracted-run /path/to/independent.csv
```

This command rejects fixture detectors, requires detections in both classes and checks the new records against all original partitions. It preserves the threshold, reports coverage and writes separate external tables and curves. No compatible independent dataset was available here. Cross-dataset performance remains unknown.

## References

- [Tan and Le, EfficientNet](https://proceedings.mlr.press/v97/tan19a.html)
- [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391)
- [Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html)
