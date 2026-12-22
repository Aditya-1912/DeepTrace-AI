# Model card · candidate detector

**Release state** — implementation and software-test checkpoints only. No research-trained detector is distributed. No empirical detection accuracy, fairness or deployment claim is supported.

## Intended use

Study facial manipulations in authorized media, teach model evaluation and investigate common failure modes. A trained version would take the largest detected frontal face, return a manipulation score and classify at a validation-selected threshold. A score within 0.10 of the threshold raises a caution. This heuristic is not a statistical interval.

## Model and sample definition

The candidates are a four-block binary CNN, ImageNet EfficientNet-B0 with a replacement head and its fine-tuned successor. See [protocol](EXPERIMENTS.md) for counts and hyperparameters. The intended research population is detectable faces from WIKI photographs and matching InsightFace edits. A full-image label may be wrong for the largest face in a multi-person image. A WIKI original is a reference label, without a guarantee against all prior editing.

## Evaluation and release conditions

Before describing a trained version, record its run ID, software versions, data rights, exclusions, split-specific class and source counts, validation selection, locked test report, error examples, calibration and transformation sensitivity. Report demographic and source coverage where valid metadata exists. Test an independent domain before any generalization claim. No audio, identity verification, liveness detection or temporal model is included.

Do not use the output for an accusation, hiring decision, identity check, law enforcement conclusion or content removal without independent evidence. Review likely harms from false positives and false negatives. Obtain permission before processing identifiable faces.
