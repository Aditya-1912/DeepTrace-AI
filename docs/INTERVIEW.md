# Presenting DeepTrace AI

## 30 seconds

I built DeepTrace AI to flag possible face edits and show which regions influenced the prediction. I compared a custom CNN with two versions of EfficientNet-B0. The fine-tuned model achieved 81.43% accuracy on 630 held-out images. It caught 285 of 315 edits, but it also flagged 87 originals. That trade-off is why I use the app to help a reviewer decide what to inspect next.

## 60 seconds

A deepfake detector can catch more edits and still become less useful. I saw that when I blurred the test images in DeepTrace AI. The model caught 20 more edits, but it also raised 106 more false alarms.

I built the project around paired originals and face edits from DeepFakeFace. I kept related images together when splitting the data so the network couldn't see one version of a photo during training and another during testing. I trained a baseline CNN, then compared a frozen EfficientNet-B0 with a selectively fine-tuned version.

I chose the final model and decision threshold on validation data. On 630 held-out images, it achieved 81.43% accuracy and 90.48% recall for edits. The Streamlit app shows the face it analyzed, a manipulation score and a Grad-CAM heatmap. It can also inspect video frames. The accuracy figure applies to still images.

## Two minutes

Suppose you upload a group photo and a detector labels it manipulated. My first question would be, “Which face did it examine?” My second would be, “How often does it flag a genuine photo?” I built DeepTrace AI to make both questions easier to answer.

I used original WIKI photographs and corresponding InsightFace edits from DeepFakeFace. I grouped related images before splitting the data and checked for near duplicates in both the full images and the face crops. I used OpenCV to find the largest frontal face, added some context around it and resized the crop to 224 by 224 pixels.

I trained a four-block CNN from scratch as a baseline. Then I used an ImageNet-pretrained EfficientNet-B0. First I trained only its classification head. Next I unfroze the last two feature blocks and kept BatchNorm fixed. That raised validation ROC-AUC from 0.838 to 0.909.

I fitted temperature scaling and chose a threshold on 632 validation images. Then I evaluated the selected model on 630 held-out images. It correctly classified 513, including 285 of 315 edits. It also flagged 87 originals. So if someone asks how much to trust a positive prediction, I explain that about three in four alerts were correct on this balanced test set. That fraction could be much lower where edits are rare.

I also ran 14 image-quality tests. Blur pushed the false-alarm count up to 193. Noise had the opposite effect. The detector missed 108 edits while its ROC-AUC barely moved. That showed me why I needed to track errors at the actual cutoff.

I put the model in a Streamlit app with Grad-CAM and sampled video analysis. My next experiment would keep the threshold fixed and evaluate a different manipulation method on independently sourced images.

## Interview questions

1. **What exactly does DeepTrace detect?** It scores a face crop for signs of manipulation. I trained it to separate WIKI originals from InsightFace edits. Its performance on fully generated portraits, other generators and independently labeled videos is still unknown.

2. **How many images did you train on?** The configuration requested 4,000 pairs before screening. Each pair has two images. I can verify 632 validation images and 630 test images. I would need the original split manifest to quote the final training count because screening removed unusable pairs.

3. **How did you prevent data leakage?** I grouped matching source IDs, available identity links and duplicates before assigning splits. I checked full images and face crops using exact hashes and perceptual hashes within five bits of each other. Unknown face donors mean I can't guarantee complete identity separation.

4. **How do you choose a face in a group photo?** An OpenCV Haar cascade finds frontal faces. I use the largest detection, add a 20% margin where possible and show that crop in the app. If another face was edited, the app may miss it. If there is no detection, it returns no score.

5. **Why EfficientNet-B0?** It let me test transfer learning with about four million parameters and run the selected model on a CPU. The smaller custom CNN gave me a baseline to measure whether pretraining and adaptation helped on the same validation set.

6. **What changed during fine-tuning?** I started from the best frozen checkpoint and trained the head plus the last two feature blocks at a learning rate of 0.00005. Trainable parameters increased from 1,281 to 1,122,865. I kept BatchNorm fixed to avoid updating its running statistics from small batches.

7. **How did you train and control overfitting?** I used AdamW and binary cross-entropy with logits. Training added flips, rotations, color changes, JPEG compression and mild blur. I reduced the learning rate when validation loss plateaued, saved the best checkpoint and stopped after three epochs without improvement.

8. **How did you select the winner?** I ranked the three stages by validation ROC-AUC and used balanced accuracy to break ties. Fine-tuning reached 0.9091, compared with 0.8384 for frozen features and 0.7347 for the CNN. Only the winner went to the held-out test.

9. **Why does a 40% score trigger an alert?** The cutoff that maximized validation balanced accuracy was 32.85%. A 40% score exceeds it. The app also warns when a score is within ten percentage points of the cutoff. That warning is a heuristic.

10. **What does temperature scaling do?** I divided the logit by a positive temperature of 1.0821 before the sigmoid. That changes score values while preserving their ranking. The validation Brier score improved only slightly, so I would check calibration again on new sources.

11. **How do you calculate recall and precision?** The model caught 285 of 315 edits, so recall was 90.48%. It issued 372 alerts, of which 285 were correct, so precision was 76.61%. Accuracy counts correct predictions from both classes, giving 513 out of 630.

12. **What if only one in ten uploads is manipulated?** If our measured rates carried over, 3,150 uploads would yield about 285 true alerts and 783 false alarms. That would put precision near 27%. This is a hypothetical calculation and helps explain why base rates matter.

13. **How can AUC stay high while recall falls?** AUC measures ranking across thresholds. Recall depends on the chosen cutoff. With additive noise, AUC changed from 0.9037 to 0.9025 while recall fell from 90.48% to 65.71%. Many edits fell below the stored cutoff.

14. **Could the model be learning image quality instead of manipulation?** Yes. Every test edit was a JPEG and the originals included some PNGs. Widths also differed by source. I would match encoding and resolution across classes, then test a new source to see whether the advantage survives.

15. **How does Grad-CAM work for a binary classifier?** I use the logit for the manipulated class and its negative for the authentic class. I average the gradients over space, weight the last feature maps, apply ReLU and resize the result. A bright region shows influence on the decision. It doesn't establish where an edit occurred.

16. **How do you classify videos?** I sample up to 32 frames at evenly spaced positions and average scores from frames with a detected face. The default is 12. A short edit could fall between samples, or different people could be selected. I would need a labeled video benchmark to measure clip accuracy.

17. **Why did you get 85% when the report says 81.43%?** I rechecked 20 pairs drawn from the original test split. The app got 34 of those 40 images right, including 19 edits. All 40 decisions agreed with Colab, including the six errors. The larger 630-image evaluation remains the benchmark.

18. **How can someone reproduce your result?** The private repository contains the selected checkpoint, aggregate results, checksums and a self-contained training notebook. I verified a fresh clone on CPU and checked that all 75 software tests passed. Running the saved model reproduces inference. Repeating training requires the original data sources and a GPU, and results can vary across runtimes.

## Résumé bullets

- Built a PyTorch and OpenCV pipeline for facial manipulation detection, grouping matched sources and near duplicates before evaluating 630 held-out DeepFakeFace images.
- Fine-tuned EfficientNet-B0 on a Tesla T4, improving validation ROC-AUC from 0.838 to 0.909 and achieving 81.43% test accuracy, 90.48% recall and 82.97% F1.
- Developed a Streamlit app for image and sampled video analysis with Grad-CAM overlays and JSON reports, and quantified how 14 image transformations affected classifier errors.

Review the [research report](REPORT.md), [two-page study](../pdf/DeepTrace-Study.pdf), [test metrics][metrics], [robustness results][stress] and [engineering audit][audit]. The GitHub links require access to the private project.

[metrics]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/test.csv
[stress]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/model/results/robustness.csv
[audit]: https://github.com/Aditya-1912/DeepTrace-AI/blob/2a167821979d968f6b40d01989c5a2203c662296/docs/FINAL_AUDIT.md
