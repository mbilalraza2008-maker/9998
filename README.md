# Fruit and Vegetable Classification Using Deep Learning

## What is included
- `train.py`: trains a transfer-learning image classifier using MobileNetV2.
- `app.py`: Streamlit app for uploading an image and predicting its class.
- `requirements.txt`: Python dependencies.
- `labels.txt`: generated automatically during training.

## Dataset supplied in the assignment
Google Drive dataset link shown in the LMS screenshot:
https://drive.google.com/file/d/1CGiAWso43GCsNo_faRq4jdDIlmwy7YI4/view?usp=sharing

Download the dataset from that link (you may need permission from your instructor), then extract it beside these files into a folder named `dataset`.

The training script expects one subfolder per class, for example:
```
dataset/
  Apple/
  Banana/
  Carrot/
  Potato/
```
The folder names become the prediction labels. If the downloaded dataset already contains `train/` and `test/` directories, set `DATA_DIR = Path("dataset/train")` in `train.py`. This starter training script makes a validation split from the selected folder; it does not use the separate test folder automatically.

## Run locally
Use Python 3.10 or 3.11.

```
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train.py
streamlit run app.py
```

Training downloads the standard pretrained MobileNetV2 weights the first time, so internet access is needed during the first training run.

## Deploy on Streamlit Community Cloud
1. Train the model locally or in a notebook.
2. Put `app.py`, `requirements.txt`, `model.keras`, and `labels.txt` in a GitHub repository.
3. In Streamlit Community Cloud, create an app and select `app.py`.
4. Deploy.

Do not upload the entire image dataset to the Streamlit app repository unless necessary. The deployed app only needs the trained model and labels.

## Notes
- The actual dataset contents were not embedded in this ZIP. Download it from the instructor's Google Drive link.
- The training script assumes a folder-per-class image dataset. If the downloaded archive has a different structure, adjust `DATA_DIR` and the loading code accordingly.
- The model is trained from your supplied dataset when you run `python train.py`; no trained model or measured accuracy is claimed before training.
