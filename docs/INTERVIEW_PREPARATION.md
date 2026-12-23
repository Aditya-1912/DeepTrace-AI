# Interview preparation

## 30-second explanation

I built DeepTrace AI to investigate facial manipulation in images and sampled video frames. It compares a custom CNN with two stages of EfficientNet-B0. I grouped related images before splitting, used validation data to choose the operating point and added Grad-CAM for inspection. Fine-tuned EfficientNet-B0 achieved 81.43% accuracy and 0.904 ROC-AUC on 630 held-out images. It caught 285 of 315 edits, but also flagged 87 originals. That error rate is why I show the confusion matrix in the app.

## 60-second explanation

A deepfake detector can appear successful by recognizing repeated people, duplicate frames or differences in compression. I designed DeepTrace to make those failure modes visible. The dataset pipeline pairs photos with their edited versions, identifies duplicates and keeps connected records in one split. A small CNN provides a baseline. EfficientNet starts from verified ImageNet weights, trains a new head and then fine-tunes its final blocks. The validation split sets the model, temperature and threshold before the held-out evaluation.

The Streamlit interface supports images, sampled video, visual explanations and downloadable reports. The private Colab notebook includes all source code and resumes from epoch checkpoints. I trained the models in Colab on a Tesla T4. Validation ROC-AUC rose from 0.735 with the CNN to 0.838 with frozen EfficientNet features and 0.909 after fine-tuning. The selected model achieved 0.904 ROC-AUC on 630 held-out images. Blur lowered accuracy from 81.43% to 67.78%, so I would prioritize testing under different capture conditions.

## Two-minute explanation

I started with a practical question. If a face classifier performs well on one collection of photos, how much of that result comes from cues unrelated to facial manipulation? JPEG quality, watermarks, image dimensions or repeated subjects can all make a benchmark deceptively easy.

I selected DeepFakeFace because the authors describe WIKI originals and a collection of InsightFace edits. The downloader pins the release, verifies both archive digests and requires enough matching source names. It records detection failures and compares image quality indicators by class. Each retained pair stays together. Exact hashes and perceptual hashes connect copies, and any available identity links join those groups. This approach reduces leakage, although unrecorded swap donors can still overlap.

The experiment compares a four-block CNN with a pretrained EfficientNet-B0. I first train the classification head with the feature extractor frozen, then fine-tune the final two feature blocks at a lower learning rate. I keep BatchNorm statistics fixed during transfer. Validation loss selects the epoch. Validation ROC-AUC selects the stage. The same validation set determines the temperature and classification threshold, so an independent test is essential.

I built a Streamlit interface to inspect crops and Grad-CAM maps, review frame scores and download reports. The robustness suite applies 14 changes to the same held-out crops. In my Colab run, the fine-tuned model achieved 81.43% test accuracy, 76.61% precision and 90.48% recall. Under Gaussian blur it flagged 193 of 315 originals, compared with 87 on the clean images. With additive noise, ROC-AUC stayed near 0.90 while recall fell to 65.71%. That showed me why a ranking metric alone cannot tell me how a fixed threshold will perform.

I verified the CPU software path, including all three training stages and a simulated interruption. The resumed run matched an uninterrupted control. I loaded the Colab export on CPU and compared browser reports with direct inference on a sample photo and a repeated-frame clip. That confirmed the app works with the trained model. I would still test on a new generator and a labeled video benchmark before making claims about either.

## Project questions

### Problem and data

1. **What does the system predict?** It estimates whether the selected face resembles the manipulated class learned during training. A reference photo receives label 0 and a manipulation receives label 1.
2. **Why choose DeepFakeFace?** The authors provide original images and InsightFace edits in separate archives. This permits source matching without decoding an entire video benchmark.
3. **Why exclude text-to-image examples?** Fully generated images would introduce a different detection problem. A system might learn to recognize a generator without recognizing edits to real faces.
4. **How many examples did you use?** The configuration targeted 4,000 pairs before screening. The export confirms 632 validation images and 630 test images. I would check the private split manifest for the exact training count.
5. **Which data did you actually run?** The GPU experiment used WIKI originals and InsightFace edits from DeepFakeFace. A separate CPU test used 30 generated patterns to check the software. Only the GPU experiment contributes classification results.
6. **What does an archive hash guarantee?** It checks that the downloaded bytes match the published digest. It cannot establish whether labels or permissions are correct.
7. **How does resumption work during a download?** A partial file provides the byte offset. The downloader checks the returned range, restarts when a server sends a complete file and verifies the finished archive.
8. **How would you investigate watermarks?** Compare corner edge density and border luminance by class, inspect representative examples, then test whether performance changes when the suspected cue is controlled.
9. **Why keep both members of a pair together?** A split across a pair lets a classifier see the source composition during training and encounter nearly the same photo at test time.
10. **How do you handle an unmatched or undetected image?** I record the exclusion and drop the incomplete pair. I would check whether those exclusions systematically favor certain faces or conditions.

### Splits and preprocessing

11. **How does SHA-256 differ from pHash here?** SHA-256 identifies exact byte matches. The DCT-based perceptual hash can match visually similar images after small changes.
12. **Why use connected components?** A and B can share a source while B and C have nearly identical crops. All three must stay together even if A and C have no direct match.
13. **How does the hash search avoid many comparisons?** I divide each 64-bit hash into six bands. At distance five or less, at least one band matches. I test the full distance for the resulting candidates.
14. **Can you guarantee no identity overlap?** No. Source identifiers help, but a swap donor could reappear without any recorded identifier.
15. **Why compare full images with crops?** A separately saved crop could reappear as another full image. Checking the two views together catches some of those cases.
16. **Why split before augmentation?** Multiple augmented copies of one source could leak across partitions. Only the training loader applies random changes.
17. **Why 224 by 224?** It is the standard input scale for the chosen B0 weights and gives the baseline a comparable input size.
18. **What happens to transparent or rotated photos?** EXIF orientation is applied, alpha is composited on white and the image becomes RGB. Damaged and oversized images are rejected.
19. **How do you handle multiple faces?** The largest detected frontal face is used and the count is reported. This rule can miss an edit on a smaller face.
20. **Why keep a crop margin?** The boundary between a pasted face and its surroundings may contain useful evidence. Excessive background can also introduce shortcuts.

### Training and evaluation

21. **Why keep a CNN baseline?** It gives a smaller, randomly initialized reference that helps assess how much ImageNet transfer adds under the same protocol.
22. **What does global pooling do?** It averages each feature channel across space. That keeps the classification head small and avoids flattening a large feature grid.
23. **Why one output logit?** A binary decision needs one real-valued output. A sigmoid maps it to a score between zero and one.
24. **Why use BCEWithLogitsLoss?** It combines the sigmoid and binary cross-entropy in a numerically stable form. Applying a sigmoid before this loss would distort the training objective.
25. **What changed in the EfficientNet head?** I replaced the ImageNet classifier with dropout and a 1,280-to-1 linear layer. Its 1,281 trainable parameters include the bias.
26. **What is the difference between freezing and evaluation mode?** Freezing disables parameter gradients. Evaluation mode also changes modules such as BatchNorm and dropout. Both matter for a frozen backbone.
27. **Why lower the fine-tuning learning rate?** Large updates could quickly disrupt useful pretrained features. I start from the best head-training checkpoint and tune only the final blocks.
28. **How is class imbalance handled?** The positive weight is the training negative count divided by the positive count. I also report balanced accuracy, precision, recall and average precision.
29. **How does a run recover after interruption?** The latest epoch contains model, optimizer, scheduler, mixed precision scaler, stopping counters and history. A stable run identifier prevents mixing incompatible experiments.
30. **How did you verify recovery?** A test interrupts a two-epoch CPU run before its second training pass. After resuming, it compares the history and every model tensor to an uninterrupted run.
31. **Why choose a threshold on validation data?** Using test labels to choose the threshold would bias the reported test result. I maximize validation balanced accuracy and retain the threshold.
32. **Why use ROC-AUC and average precision?** ROC-AUC measures ranking across operating points. Average precision highlights how many positive predictions are correct across recall levels and depends on prevalence.
33. **What is temperature scaling?** I divide logits by a positive number fitted on validation log loss. It changes probability sharpness while preserving ranking apart from numerical ties.
34. **What is the Brier score?** It is the mean squared difference between the predicted probability and binary target. Lower is better, but calibration should also be examined by subgroup.
35. **Which model won?** Fine-tuned EfficientNet-B0 won with a validation ROC-AUC of 0.909. Its threshold was 0.32848 and its temperature was 1.08208. With these fixed, test ROC-AUC was 0.904 and F1 was 82.97%.

### Interpretation, video and engineering

36. **How does Grad-CAM work here?** Gradients of the selected class score weight the final feature maps. The method combines positive contributions and resizes the result to the crop.
37. **How do you explain an authentic prediction?** The model has one manipulation logit, so I differentiate its negative to target the opposite decision.
38. **Why can a frozen network still produce Grad-CAM?** The input tensor requests gradients, keeping a computation graph through frozen layers. A temporary hook captures the activation and is always removed.
39. **Does a hot region prove manipulation?** No. It shows that the region influenced a model decision. Background textures or compression could explain the response.
40. **What do the robustness tests isolate?** They perturb fixed held-out face crops at a fixed threshold. A separate end-to-end experiment would be needed to include face detector failures.
41. **How is a video scored?** I sample evenly spaced frames and average scores from frames with detected faces. The timeline retains individual scores and coverage, and a user can inspect a selected frame.
42. **What does the video model miss?** Short edits between samples, altered speech and inconsistent motion can all be missed. The system has no audio or temporal classifier.
43. **What protects against an untrained app prediction?** The loader requires a compatible artifact with a saved threshold and rejects fixture checkpoints. Without one, the app offers previews and explains why scoring is disabled.
44. **How do you protect uploads?** The app limits sizes, validates formats, keeps images in memory, uses temporary video storage and leaves original media out of JSON reports. Hosting policies still matter.
45. **What would you improve first after training?** I would match source resolution and compression across classes, then test on independent data at the original threshold. Blur raised the false positive rate from 27.62% to 61.27%, so image quality is a priority.
