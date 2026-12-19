# Wall Crack Analyzer


A local Streamlit tool for documenting visible crack patterns in wall photos. Load a photo, review the suggested visual pattern, and export a PDF record. The default image analysis does not need a trained model, a dataset, a GPU, or an API key.


**A photo is not a structural inspection.** This tool cannot determine a crack's cause, severity, whether a building is safe, or how to repair it. Consult a qualified structural professional if you are concerned. Any calibrated length or width is an estimate, not an engineering measurement.


## Run locally


Use Python 3.11 or 3.12. From the repository root:


```sh
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: use .venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


Open the local URL that Streamlit prints. If the PowerShell script is blocked, you can skip activation and run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe -m streamlit run app.py` directly.


## Try it without sharing a real photo


```sh
python examples/make_demo_photo.py
```


Upload `examples/demo_wall.png` in the interface and run the analysis. Check the suggested visual pattern and try downloading a PDF. The generated picture is a synthetic smoke-test input, not a real wall photo or an accuracy benchmark.


This release does not display physical crack dimensions. A photo without a known scale in the same plane cannot establish reliable dimensions. Treat these results as visual observations, not a safety assessment.


## Photos and optional machine learning


The supported app does not save uploaded photos to disk or collect them for retraining. It keeps the image and result in the active session for display and export. A PDF you explicitly download can contain the photo. If you run Streamlit on a remote machine, the uploaded photo is processed on that machine; do not treat a hosted instance as private by default.


The optional ML mode is off by default. Use only checkpoints you trained yourself or obtained from a source you trust and independently reviewed. See [data and model provenance](DATA_AND_MODELS.md) for the extra installation, setup, and dataset format.


## Contributing


Start with [CONTRIBUTING.md](CONTRIBUTING.md). Helpful contributions include reproducible bugs, calibration edge cases, accessible reporting, and evaluation using properly licensed data.


## Verification


Run `python -m unittest discover -v` to exercise the automated checks. The tests use synthetic inputs, do not download models, and do not require paid services.


## Licensing status

The project’s original source code and documentation are available under the [MIT License](LICENSE). Model weights, datasets, user photos, and third-party materials are not covered by that license. The legacy checkpoint is unsupported and is not needed to run the app. See [Data and Models](DATA_AND_MODELS.md) before using or redistributing any model or dataset.
