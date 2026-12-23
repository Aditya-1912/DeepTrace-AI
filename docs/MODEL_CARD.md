# Model card · DeepTrace AI

**Run `dff-1edfb4ccdddc1cf6`** uses an ImageNet-pretrained EfficientNet-B0 for binary facial manipulation classification. The [private repository](../model/) includes the selected detector and aggregate evaluation artifacts. The underlying images and training checkpoints stay outside Git.

## Intended use

Inspect authorized media, study transfer learning and examine failure modes. The app selects the largest detected frontal face, adds a 20% margin, resizes to 224 × 224 and applies ImageNet normalization. It computes a manipulation score as `sigmoid(logit / 1.0820794)` and assigns class 1 at or above **0.32847588**. The app warns within 0.10 of that threshold. This is a heuristic with no statistical coverage guarantee.

## Training and selection

The dataset pairs WIKI photos (0) with InsightFace edits (1) from [DeepFakeFace](DATASET.md). The training pipeline groups source pairs and known duplicates before splitting. The research configuration requests 4,000 pairs before screening. The serving export omits the retained training count and split manifests.

The winning stage starts from the best frozen-backbone checkpoint and fine-tunes the last two feature blocks with BatchNorm fixed. It updates 1,122,865 of 4,008,829 parameters. Epoch 4 was selected by validation loss. On 632 validation images, the fine-tuned model reached a ROC-AUC of 0.909, compared with 0.838 for the frozen backbone and 0.735 for the custom CNN. See the [experiment protocol](EXPERIMENTS.md).

## Held-out evaluation

| Actual class | Predicted authentic | Predicted manipulated |
|---|---:|---:|
| WIKI original | 228 | 87 |
| InsightFace edit | 30 | 285 |

The Colab export reports 81.43% accuracy, 0.904 ROC-AUC, 0.898 average precision, 82.97% F1, 76.61% precision, 90.48% recall and 72.38% specificity on 630 images. The Brier score was 0.1276. Confusion counts agree with the threshold-based metrics. Per-image scores were absent, so ranking and probability metrics could only be read from the export.

## Failure modes

- **False accusations.** The model flagged 27.62% of authentic test images. With Gaussian blur of radius 1.2 this rose to 61.27%. Precision will also depend on manipulation prevalence.
- **Missed edits.** It missed 30 of 315 edits on the clean split and 108 of 315 with additive noise of standard deviation 5.
- **Scope.** An image label may describe a smaller face in a group. A WIKI original can have prior edits. Renderer, compression and dimensions can correlate with class. Generalization to new subjects, generators, populations and capture conditions remains unmeasured.
- **Video.** The aggregate is a mean over sampled frames where a face was found. There is no temporal model, audio analysis, independent video calibration or video accuracy estimate.
- **Explanation.** A Grad-CAM map shows regions that influence the model. It cannot prove which pixels, if any, were edited.

Keep uploads and artifacts private. Seek independent evidence before drawing conclusions. Avoid using predictions to make accusations, verify identity, remove content or make high-stakes decisions.
