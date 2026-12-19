# Contributing

Run the [local quickstart](README.md#run-locally) first, then generate the synthetic demo image and try the upload, analysis, and PDF flow. The core app should work without PyTorch, a checkpoint, or a training dataset.

- **Report a bug:** include the Python version, OS, steps to reproduce, expected behavior, and actual behavior. Use synthetic or anonymized images that you have permission to share. Do not attach photos with private details or raw training data.
- **Propose a change:** keep the scope small, explain the behavior affected, and include a reproducible test or manual check. Changes to measurements should cover both calibrated and uncalibrated inputs. For UI or report changes, verify the Streamlit upload flow and PDF download.
- **Data or models:** review [data and model provenance](DATA_AND_MODELS.md) before proposing a dataset, image, or checkpoint. Never commit local model outputs, uploads, credentials, or unverified third-party material.
- **Safety and privacy:** keep descriptions focused on observations. Do not infer structural safety, diagnoses, or repair instructions from a photo. Do not silently retain submitted photos.

The synthetic example is for smoke testing and does not validate the accuracy of any heuristic or model.
