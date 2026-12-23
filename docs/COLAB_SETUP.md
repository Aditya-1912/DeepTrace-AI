# Run the private project on a free GPU

Run `dff-1edfb4ccdddc1cf6` is already saved in the private repository under [model/](../model/). To use that model, follow the [CPU app guide](DEPLOYMENT.md). Rerun the notebook only to reproduce or extend the experiment.

## Open the self-contained notebook

1. Confirm permission to use the [selected dataset](DATASET.md) and store private research outputs. Save [DeepTrace_AI_Complete.ipynb](../notebooks/DeepTrace_AI_Complete.ipynb) from your clone or the GitHub notebook page using **Download raw file**.
2. In [Google Colab](https://colab.research.google.com/) sign in and choose **File → Upload notebook**. Upload the .ipynb file. All source modules and YAML settings are embedded. There is no GitHub credential step and no Python code to edit.
3. Choose **Runtime → Change runtime type**, select a free **T4 GPU** or another available free CUDA GPU and save. Select **Runtime → Run all**. Authorize Google Drive when prompted. Do not buy compute. If no free GPU is available, try the fallback below.
4. Section 03 must show a GPU name for research mode. A CPU runtime runs a software test only. GPU mode first runs a small preflight on generated inputs in a separate folder. Section 07 then requests the two real research archives.
5. Check the pairing inventory, face exclusions, training examples and split counts when reviewing the completed run. Section 25 prints the verified private export path. Only a successful run whose folder starts with `dff-` is eligible for research review.

## Storage and recovery

Keep at least 5 GiB free on the runtime and room for checkpoints, private example figures and the ZIP in Drive. The notebooks download about 2.85 GB of compressed data plus ImageNet weights. High-frequency images remain on the runtime under `/content/deeptrace_data`. A Colab research folder is organized as follows.

```text
MyDrive/DeepTrace-AI/dff-<run-id>/
  checkpoints/
  figures/
  logs/
  manifests/
  results/
  exports/dff-<run-id>.zip
  exports/serving.zip
  exports/serving.sha256
```

For a new run, keep both serving files together if you want to transfer the model. The existing app already has its own copy of the original trained detector. Adding the checksum to the ZIP or recompressing it changes the archive digest. The larger run archive includes private examples and training states. Keep it in protected storage for audits.

After interruption, run the same notebook from the top with the same Drive account. Local caches may have been lost. Reacquisition and verification can repeat. The experiment key includes input fingerprints, source code and configuration. Changed inputs or code get a separate directory. Matching stages restore the most recent complete epoch or skip completed training. Evaluation and export can be regenerated. Never run two writers against the same folder. Preserve a copy of important results before rerunning on a different runtime.

## Failure handling

- **CPU detected** — section 03 prints SOFTWARE TEST ONLY. Do not interpret the export as research performance. Switch to an available free GPU and restart the session.
- **Drive authorization denied** — grant access only if comfortable storing the private results in that account. A denied mount stops the Colab research path.
- **Archive unavailable** — verify permitted access to huggingface.co and its signed CDN host. The Cloud failure occurred on us.aws.cdn.hf.co. Colab uses its own network policy. The code never falls back to fabricated labels.
- **Integrity or source mismatch** — stop and compare the published revision, lengths and hashes with [the dataset record](DATASET.md). Preserve an invalid cache separately. Do not bypass verification. A different layout needs a reviewed adapter.
- **Memory pressure** — training halves the batch after a CUDA out-of-memory exception and retries the last complete epoch. If the smallest batch fails, use another free session.
- **Notebook parity** — after any source change, run `python scripts/build_notebook.py` followed by `python scripts/verify_notebook.py` in the activated development environment.

## Kaggle fallback

Import the same notebook into a **private** Kaggle Notebook. Enable internet and a free GPU in notebook settings, then run all cells. Kaggle uses `/kaggle/working/DeepTrace-AI/` and does not attempt to mount Drive. Save private outputs before losing the session. For resumption across sessions the prior run directory must be restored under that working directory. Kaggle access, quotas and persistence were not tested here.

## Recover the original example pairs without Drive

Open [DeepTrace-Get-Images.ipynb](../notebooks/DeepTrace-Get-Images.ipynb) in Colab. Leave the CPU runtime and original settings in place, then choose **Runtime → Run all**. The notebook uses the embedded checksums to retrieve the original sample from DeepFakeFace. It downloads `DeepTrace-Image-Pairs.zip` to your browser. If the browser blocks the download, use Colab's Files panel. The ZIP contains 10 training and 20 held-out pairs. Use only `test/` to check accuracy.

Use `USE_SAVED_SPLIT` only for custom sampling with an existing split manifest. With default settings, the notebook reads no Drive files and does not include earlier model predictions. The [local evaluation command](../README.md#recheck-the-20-test-pairs) recomputes predictions from the detector in Git.
