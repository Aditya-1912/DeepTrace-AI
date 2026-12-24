# DeepTrace AI downloads

**To run the app, choose [DeepTrace-AI.zip](DeepTrace-AI.zip).** On the file page, click **Download raw file**. Extract it once and open the folder that contains `app.py`. Follow the [setup steps](../README.md#run-from-a-fresh-clone) starting with the virtual environment. Once the CPU dependencies are installed, the included model works offline.

These archives contain private project materials. Keep them within the authorized project team.

## Choose a package

| Download | Contents |
|---|---|
| [DeepTrace-AI.zip](DeepTrace-AI.zip) | Runnable snapshot of [revision 38f315c](https://github.com/Aditya-1912/DeepTrace-AI/tree/38f315c9b08cf29de16fedcfe43acbcadc56e2b7) with app, model, dependencies list, training code, both notebooks, documentation, study PDF, results and tests. The download library is excluded to avoid nested copies. |
| [DeepTrace-Results.zip](DeepTrace-Results.zip) | Run metadata, validation, full test, robustness and grouped error tables, six plots, and the 40-image CPU check. |
| [DeepTrace-Study-Pack.zip](DeepTrace-Study-Pack.zip) | Research report, 18 interview questions with timed pitches, and the two-page study. Extract all three files together to preserve their links. The [extended 45-question guide](../docs/INTERVIEW_PREPARATION.md) is in the full project. |
| [DeepTrace-Image-Pairs-Recovery.zip](DeepTrace-Image-Pairs-Recovery.zip) | Standalone Colab recovery notebook, sample checksums and the saved 40-image score table. Contains no face photos or original filenames. |
| [serving.zip](serving.zip) and [serving.sha256](serving.sha256) | The original verified 12-file deployment package. Keep the checksum beside the archive. The current app already has the same payload under [model](../model/). |

For the newest repository contents including the download library, use **Code → Download ZIP** on [main](https://github.com/Aditya-1912/DeepTrace-AI/tree/main). The packages above are fixed snapshots.

## Verify a download

From the repository root on Linux, run `(cd downloads && sha256sum -c SHA256SUMS)` to check every package against the [recorded checksums](SHA256SUMS). For an individual ZIP, compare its SHA-256 value with the corresponding row. On Windows, use `Get-FileHash .\DeepTrace-AI.zip -Algorithm SHA256` in the folder containing that file.

## Results and recovery

The [630-image test](../model/results/test.csv) yielded 513 correct predictions (81.43%). The [40-image check](../evaluation/DeepTrace-Test-Results.csv) covers 20 pairs drawn from that same test set. All 40 predictions agreed with Colab, including six mistakes. Use the full test split for benchmark accuracy.

The private image ZIP and full training data stay outside Git. The [pair notebook](../notebooks/DeepTrace-Get-Images.ipynb) can rebuild the original sample from the pinned dataset when the publisher is reachable. The [training notebook](../notebooks/DeepTrace_AI_Complete.ipynb) contains the training code and configuration. Keep the private Drive run to resume an interrupted experiment or audit the original split. The inference checkpoint omits the optimizer, epoch history and private manifests.

## Earlier exports

These files preserve the original downloads byte for byte. They predate the current app and study materials. Use the package at the top of this page for a new installation.

| Earlier file | Version |
|---|---|
| [legacy/DeepTrace-AI.zip](legacy/DeepTrace-AI.zip) | Initial source snapshot at `3dc48f6`, before the trained detector was integrated. |
| [legacy/DeepTrace-AI-source.zip](legacy/DeepTrace-AI-source.zip) | Source snapshot at `bdc0845` with the research results documented. |
| [legacy/DeepTrace-AI-private.zip](legacy/DeepTrace-AI-private.zip) | Same source revision with the verified deployment archive and its checksum. |
