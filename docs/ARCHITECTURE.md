# Architecture and data contracts

The experiment controller in `src/experiment.py` exposes a method for each notebook stage. It also supports `python -m src.experiment --smoke` for the full CPU integration path. The CLI without that flag requires CUDA and uses the research dataset.

```mermaid
flowchart TD
  A[Verified archive pair] --> B[Inventory and face boxes]
  B --> C[Source and duplicate graph]
  C --> D[Training groups]
  C --> E[Validation groups]
  C --> F[Held-out groups]
  D --> G[Augment and train]
  G --> H[CNN]
  G --> I[ImageNet head training]
  I --> J[Fine-tune final blocks]
  H & I & J --> K[Best stage checkpoints]
  E --> K
  K --> L[Validation comparison]
  L --> M[Selected model and operating point]
  F --> N[Test, Grad-CAM and perturbations]
  M --> N
  M --> O[Streamlit CPU inference]
```

| Boundary | Contract |
|---|---|
| Acquisition | `download_data.py` pins a revision and verifies length, SHA-256 and extracted member CRC. It uses locally generated file names and records original member names. |
| Inspection | `dataset.py` stores dimensions, source, label, identity when available, raw and crop hashes, quality features, detection count, crop coordinates and decode errors. |
| Partition | `splitting.py` forms connected components. A shared source or a chain of near matches binds all related rows. Supplied official partitions must also pass the audit. |
| Pixel path | `preprocessing.py` corrects EXIF orientation and converts to RGB, compositing transparency on white. `face_detection.py` returns boxes from largest to smallest. A single box is selected before resize. |
| Training | `models.py` and `train.py` produce one logit per face. Target 1 denotes manipulated. Only training loaders shuffle and augment. |
| Evaluation | `evaluate.py` freezes a detector with a threshold and temperature before test prediction. `robustness.py` reuses its operating point. `external.py` checks a separate manifest for overlap. |
| Serving | `inference.py` reconstructs a CPU model from a trusted state dictionary. The Streamlit process locks shared forward passes and hook registration. `reporting.py` emits an in-memory JSON document. |
| Private export | `dashboard/bundle.py` verifies the local archive digest, expanded size and 12 allowed members before extracting into temporary storage. `src/serving.py` applies equivalent restrictions to direct HTTPS downloads. |
| Dashboard | `dashboard/performance.py` displays metrics only after the evaluation run, selected model, operating point, confusion counts, error totals and robustness comparisons agree. |
| Video | `video_processing.py` samples evenly spaced frame indices and takes the arithmetic mean over detected faces. It includes the frame timestamps and sample coverage. |

## Shapes and gradients

The CNN halves spatial resolution at each max pool. Output maps are 32×112×112, 64×56×56, 128×28×28 and 256×14×14. Global average pooling gives 256 scalars. A 128-unit ReLU layer and dropout 0.4 precede the single logit. EfficientNet-B0 has 1,280 pooled features, dropout 0.3 and one output. Frozen blocks use evaluation behavior. The final two feature blocks re-enable gradients during fine-tuning, keeping BatchNorm parameters and running statistics fixed.

The probability estimate is sigmoid(logit / temperature). A score at or above the saved threshold selects class 1. Grad-CAM differentiates the signed logit with respect to the last feature map. Input gradients keep the graph available even for a frozen network. Spatially averaged gradients weight the activation channels. ReLU, interpolation and per-image normalization produce a 224×224 map. A constant response yields no localized attribution. A finally block removes the hook even when a forward pass fails.

## Durable state

An experiment key hashes the configuration, inspected inventory without machine-specific paths and Python sources. State lives under a run-specific directory. The last checkpoint stores the epoch, optimizer, learning-rate scheduler, AMP scaler, stopping state and history. The best checkpoint holds weights selected by validation loss. Separate artifacts protect the best stage from a later bad epoch. Writes use a temporary file and replacement in the same directory.

A restart regenerates the local data and computes the key again. Completed stages are skipped. Partial stages resume at the next epoch. Per-epoch seeds reproduce CPU data order in the tested setup. Keep only one active writer per run. Cloud storage consistency and hardware changes can affect recovery.
