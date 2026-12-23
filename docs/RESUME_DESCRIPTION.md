# DeepTrace AI — Explainable Deepfake Detection

*Python, PyTorch, EfficientNet-B0, OpenCV, scikit-learn, Grad-CAM, Streamlit*

- Built a facial manipulation classifier on DeepFakeFace, improving validation ROC-AUC from 0.735 with a custom CNN to 0.909 with selective fine-tuning of ImageNet-pretrained EfficientNet-B0.
- Applied temperature scaling and tuned the decision threshold on validation data, achieving **81.43% accuracy, 0.904 ROC-AUC and 90.48% recall** on 630 held-out images.
- Developed a Streamlit app for image and sampled video analysis with Grad-CAM heatmaps and JSON reports. Tested 14 image transformations and identified a 13.65 percentage point accuracy drop under Gaussian blur.
