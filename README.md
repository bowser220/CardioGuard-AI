# CardioGuard AI — Streamlit web application

## Run locally

1. Place `cardioguard_model.pkl` in this directory (exported from the Colab training notebook).
2. Install dependencies: `pip install -r requirements.txt`
3. Start the app: `streamlit run app.py`


## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and the model file.
2. Open https://share.streamlit.io/ and connect your GitHub account.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy and wait for the build to finish.


## Safety note

Educational research prototype only. Not clinically validated, not a diagnostic tool, and not a future cardiovascular risk estimator. The probability is for the dataset-defined positive class. Do not use it for treatment or emergency decisions. Only load trusted pickle/joblib model files.
