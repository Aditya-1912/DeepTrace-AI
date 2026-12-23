# Dataset decision and access record

## Selected research task

Use the WIKI originals and InsightFace edits from [OpenRL/DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace), released with [Song et al., 2023](https://arxiv.org/abs/2309.02218). The [publisher’s card](https://huggingface.co/datasets/OpenRL/DeepFakeFace/blob/eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c/README.md) describes four archives of 30,000 images each. These are publisher counts. A separate Colab run processed the two selected sources. Its [aggregate tables](EXPERIMENTS.md) document 632 validation images and 630 held-out images. Counts after filtering for the training partition require the private split manifest.

The design samples 4,000 matched sources with a fixed seed, aiming for 8,000 images before screening. Class 0 is an IMDB-WIKI photo and class 1 is its inferred source match from the InsightFace archive. The other two archives, text-to-image and diffusion inpainting, are excluded. This evaluates a single facial manipulation family. The available information does not establish demographic balance, donor identities or independent coverage of people.

| File | Bytes from publisher | SHA-256 from LFS metadata |
|---|---:|---|
| wiki.zip | 1,766,572,515 | `e83b55d6692d54e5aad38427531fa831bf30d1051ccc4267d4db90f03aaa7136` |
| insight.zip | 1,081,375,437 | `3265a6f1eed49c55068c88929608d31c38db4588d942b9679b5f5ed1479ba5d7` |

The Hugging Face API returned metadata and both pinned resolve URLs returned HTTP 302. Their linked lengths and checksums matched the constants. The Cloud network refused the redirected `us.aws.cdn.hf.co` connection with HTTP 403. A permission change did not complete. This workspace could verify the serving archive from Colab, but could not independently download and check the source archives or review the excluded cases.

The card uses an OpenRAIL metadata tag and also shows Apache 2.0 in a code block. Neither resolves all underlying photo rights. Review the [IMDB-WIKI terms](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/), the publisher terms and applicable permission requirements before research use. Do not redistribute archives, examples, derived images or checkpoints without clearance. The project grants no dataset rights.

## Alternatives considered

The following are candidate sources for future authorized experiments. The figures summarize published descriptions. Original gated downloads and current byte sizes were not verified. Third-party Hugging Face mirrors do not establish redistribution rights. No Kaggle credentials were used.

| Source | Research strengths | Access, size and split implications |
|---|---|---|
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | 1,000 original sequences, four core manipulation methods and compression variants. Published source pairs and split lists. | Access agreement and repeated video decoding. Select official groups before extracting frames. |
| [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) | 590 celebrity originals and 5,639 synthesized videos plus additional YouTube originals. Useful for higher-quality swaps. | Request process, class imbalance and repeated celebrity identities. Preserve the published test list and check identity overlap. |
| [DFDC](https://www.kaggle.com/c/deepfake-detection-challenge/data) | More than 100,000 challenge clips with many actors and manipulation pipelines. Training metadata links many fakes to originals. | Large multipart download and competition conditions. Official hidden evaluation is separate. Prioritize source groups and authorized subsets. |
| [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) | Roughly 20,000 audiovisual clips, 500 identities and several audio/video manipulation combinations. | Request and licensing review. Labels must distinguish audio-only changes from face changes. Check author partitions. |
| DeepFakeFace | Image archives simplify sampling and avoid thousands of near-identical video frames. | Selected pair is about 2.85 GB. The card specifies no official partition. Filename correspondence is a runtime check. |

## What the pipeline verifies

- The downloader resumes partial HTTP requests when supported, rechecks cached files, rejects unexpected response lengths and verifies the full SHA-256 before opening a ZIP. It never extracts arbitrary paths.
- The index recognizes WIKI-style ID, date and year stems or identical basenames. It stops on ambiguous identifiers or too few matches. Compare paired samples against the source release before interpreting results. A filename is a pairing heuristic.
- The inventory includes class, format, width, height, bits per pixel, JPEG quantization, border brightness, corner edge density, luminance histograms, per-image RGB means and face detection coverage. Compare the saved figures and shortcuts.csv. Dense corner edges can suggest a watermark but cannot establish one.
- A corrupt image, undetected face or conflicting identical crop can remove the entire source pair. Review exclusion rates by class. The selected frontal face can differ across a pair with multiple people.
- WIKI identifiers are source proxies. Unavailable donor identities remain unknown. If supplied, video, related_source, identity and donor_identity columns participate in grouping. Exact hashes and 64-bit perceptual hashes at Hamming distance at most five connect related records, including full image to crop matches. The audit runs before training and again on export.
- Unknown identities, unrecorded donors, heavily transformed copies and systematic shortcuts can still cross partitions. A group-aware split cannot certify identity disjointness without complete identity metadata.
