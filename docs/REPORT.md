# How many face edits did DeepTrace AI catch, and what did it flag by mistake?

**DeepFakeFace · WIKI and InsightFace · EfficientNet-B0 · Tesla T4 · Seed 42**

DeepTrace AI detected **285 of 315 edited faces** and incorrectly flagged **87 of 315 originals**. That gave 81.43% accuracy on 630 held-out images. The most revealing result came from blurring the same face crops. The detector found 20 more edits, yet it also raised 106 more false alarms. Recall rose to 96.83% while accuracy fell to 67.78%. A reviewer who looked only at recall would draw the wrong conclusion about image quality.

[Two-page study](../pdf/DeepTrace-Study.pdf) · [Interview guide](INTERVIEW.md) · [Validation results][validation] · [Test results][test] · [Stress tests][stress] · [Run record][run]

## Question and design

We asked whether adapting an ImageNet model helps distinguish original photographs from face edits, and how ordinary image processing changes its mistakes. The [DeepFakeFace dataset][data] supplies WIKI photographs and InsightFace edits. Matching the two by source lets us keep a photograph and its edited counterpart in the same partition. Fully generated portraits and other manipulation methods fall outside this experiment.

The [training configuration][config] requested 4,000 source pairs before screening. The pipeline checked archive hashes, decoded the images and used an OpenCV Haar cascade to find frontal faces. It selected the largest detection and added a 20% margin on each side where space allowed. If either member of a pair failed screening, the pipeline excluded the incomplete pair. The retained training count requires the original split manifest. The 8,000 candidate files therefore cannot be reported as the training set size.

[Split construction][split] linked records through source IDs, available identity information, identical file or crop hashes and near-duplicate perceptual hashes. It grouped connected records before targeting a 70/15/15 train, validation and test split. There were **632 validation images** and **630 test images**, both balanced by class. Unknown donor identities limit claims about separation by person. All reported classification metrics apply to images that passed face screening.

## What fine-tuning changed

We resized RGB crops to 224 × 224 and applied ImageNet normalization. Only training used flips, rotations, brightness and contrast changes, JPEG recompression and mild blur. The three stages used AdamW, weighted binary cross-entropy on logits and a learning-rate reduction when validation loss plateaued. The training loop saved the checkpoint with the lowest validation loss in each stage.

| Stage | Trainable parameters | Initial learning rate | Epoch limit | Validation ROC-AUC | Validation accuracy |
|---|---:|---:|---:|---:|---:|
| Four-block CNN trained from scratch | 421,921 | 0.001 | 12 | 0.7347 | 68.67% |
| EfficientNet-B0 with frozen features | 1,281 | 0.001 | 6 | 0.8384 | 76.42% |
| EfficientNet-B0 with selective fine-tuning | 1,122,865 | 0.00005 | 4 | **0.9091** | **82.75%** |

Starting from the best frozen-stage checkpoint, we updated the classifier and the final two feature blocks while keeping backbone BatchNorm parameters and running statistics fixed. Compared with the frozen model, fine-tuning gained **0.0706 ROC-AUC** and **6.33 percentage points of validation accuracy**. These are within-run validation differences. Only the selected model proceeded to the locked test split.

We ranked stages by validation ROC-AUC, with balanced accuracy as the tie-breaker. For each stage, the [evaluation code][evaluation] fitted a positive temperature by minimizing validation log loss, then chose the threshold that maximized balanced accuracy. Ties favored a cutoff closer to 0.5. For the winner, the score was `sigmoid(logit / 1.082079)`, with scores at or above **0.328476** classified as manipulated. Its validation Brier score moved from 0.12452 to 0.12444 after scaling. That small change gives little evidence about probability calibration on unfamiliar data.

## What the 630 test decisions mean

| Actual image | Predicted authentic | Predicted manipulated | Total | Correct |
|---|---:|---:|---:|---:|
| WIKI original | 228 | 87 | 315 | 72.38% |
| InsightFace edit | 30 | 285 | 315 | 90.48% |
| **Total** | **258** | **372** | **630** | **81.43%** |

The model classified 513 images correctly. Of 372 alerts, 285 were true edits, giving **76.61% precision**. Of 315 edits, 285 triggered alerts, giving **90.48% recall**. F1 was 82.97%, specificity was 72.38% and the false-positive rate was 27.62%. The saved test table reports ROC-AUC of 0.9037, average precision of 0.8979 and a Brier score of 0.1276.

**How often would an alert be right outside a balanced test?** Consider a hypothetical queue of 3,150 images with 315 edits and 2,835 originals. If the measured class-specific rates held, DeepTrace would find 285 edits and flag 783 originals. Only 26.69% of alerts would correspond to edits. This illustration changes the prevalence alone. A different camera, generator or upload process could change the error rates too.

## What image quality changes

We applied [14 transformations][stress] to the same test crops and fixed the model, temperature and threshold. This isolates the classifier's response after face selection. A full upload can also change which face the detector finds.

| Selected condition | Accuracy | Change in points | Recall | Originals flagged | Edits missed | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Unmodified crops | 81.43% | 0.00 | 90.48% | 87 | 30 | 0.9037 |
| JPEG quality 70 | 77.78% | -3.65 | 91.11% | 112 | 28 | 0.8835 |
| JPEG quality 30 | 73.33% | -8.10 | 92.06% | 143 | 25 | 0.8642 |
| Resize to 96 × 96 | 70.95% | -10.48 | 93.02% | 161 | 22 | 0.8354 |
| Gaussian blur, radius 1.2 | 67.78% | -13.65 | 96.83% | 193 | 10 | 0.8169 |
| Additive Gaussian noise, σ = 5 | 78.25% | -3.17 | 65.71% | 29 | 108 | 0.9025 |

**Blur shifted decisions toward manipulation.** The number of alerts rose from 372 to 498. Of the 498 alerts, 305 were correct. Precision fell to 61.24%. Blur caused the largest accuracy loss across all 14 conditions.

**Noise exposed a different failure.** ROC-AUC changed by just 0.0012, yet the model missed 108 edits, up from 30. AUC measures how well scores rank examples across thresholds. A fixed cutoff can miss many more edits even when the ranking changes little. Both measures matter for the deployed app.

**Potential shortcuts remain.** All 315 edits were JPEGs. The originals included 304 JPEGs and 11 PNGs. The [error groups][errors] also differ in average width. These patterns suggest a useful control experiment. Match resolution and encoding across classes, keep source groups intact and repeat the evaluation on new images. The current summaries cannot show which cues the network actually used.

## From Colab to the application

The T4 run recorded 1.786 ms per image for batched model computation and output transfer. That timing excludes decoding, face detection, Grad-CAM and the interface. The Streamlit app loads the selected detector on CPU and checks the model and aggregate results against a pinned checksum manifest.

The app uses the signed class logit for Grad-CAM. The overlay highlights regions that influenced the selected prediction. It cannot locate an edit with pixel-level certainty. For video, the app samples frames, scores the largest frontal face in each usable frame and averages those scores. A short edit can fall between samples, and the largest face can change between frames. **Video accuracy remains unmeasured.**

| Reproduction check | Result | What it establishes |
|---|---|---|
| [Private clone][audit] | 12 verified model files and 75 automated tests passed | The checked version can load the detector and exercise the app locally. |
| [20 held-out pairs][pairs] | 40/40 decisions matched Colab | The local scoring path reproduced the saved labels for this sample. |
| Same pairs against dataset labels | 15/20 originals and 19/20 edits correct | 34/40 correct, or 85%. These images already belong to the 630-image test split. |

Agreement with Colab and accuracy answer different questions. On pair 011, for example, the edit scored 27.40%, below the 32.85% threshold. Both environments reproduced the same mistake. The 20 training examples in the downloaded archive were excluded from this check.

## Scope and next experiment

The evidence comes from one training seed, one image dataset and one manipulation family. The next experiment should freeze the detector and threshold, check a separately sourced dataset for overlap with the original split and report both face-detection coverage and classification errors. A video study needs clip-level labels and splits grouped by source video. Until those checks are available, use DeepTrace to prioritize human review. Neither a score nor a heatmap establishes authenticity.

**Evidence record.** Run `dff-1edfb4ccdddc1cf6` used a Tesla T4 in Colab. The [training notebook][notebook] and linked results refer to repository revision `2a16782`. Repository links require authorized access to the private DeepTrace AI project.

[data]: https://huggingface.co/datasets/OpenRL/DeepFakeFace/tree/eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c
[validation]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/validation.csv
[test]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/test.csv
[stress]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/robustness.csv
[run]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/provenance.json
[config]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/configs/config.yaml
[split]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/src/splitting.py
[evaluation]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/src/evaluate.py
[errors]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/errors.csv
[audit]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/docs/FINAL_AUDIT.md
[pairs]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/scripts/evaluate_pairs.py
[notebook]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/notebooks/DeepTrace_AI_Complete.ipynb
