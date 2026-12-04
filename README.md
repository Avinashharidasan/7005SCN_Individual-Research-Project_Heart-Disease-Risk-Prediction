# HeartWise — Heart Disease Risk Prediction Research Prototype

A Flask web application using the supplied trained SVM pipeline. It includes account registration/login, a prediction dashboard, saved prediction history, an About page, and an **Google Gemini API-powered educational heart-health chatbot**.

## Important model compatibility note
The supplied pickle was created with scikit-learn 1.6.1. This project pins `scikit-learn==1.6.1` because scikit-learn pickle files are version-sensitive. Do not load this pickle from an untrusted source.

## Features
- Sign up and login (passwords stored as salted hashes)
- SVM predictions using the complete saved preprocessing + classifier pipeline
- Estimated positive-class probability chart
- Per-user prediction history
- Dashboard summary and history chart
- About page
- Generative AI chatbot using the Google Gemini API; short conversation context is maintained in the browser while the chat page is open

## 1. Installation (Windows / PyCharm)

1. Extract the ZIP and open `heart_disease_web_app` in PyCharm.
2. Install Python 3.11 (recommended) and create a virtual environment.
3. Run these commands in the project terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

## 2. Configure Gemini

Create your own API key at https://aistudio.google.com/apikey. Create or update `.env` in the same directory as `app.py`:

```dotenv
GEMINI_API_KEY=your_own_api_key
GEMINI_MODEL=gemini-2.0-flash
FLASK_SECRET_KEY=replace_with_a_random_secret
```

The model name above is the code default, not a guarantee of current availability. Choose a Gemini model enabled for your API project if necessary. Generate a random Flask secret with `python -c "import secrets; print(secrets.token_hex(32))"`. Never distribute a real API key or secret. The supplied ZIP contains an `.env` file; replace its credentials and rotate any exposed keys before sharing. Gemini requires internet access and may incur API charges. Prediction functionality does not require a Gemini API key.

## 3. Run the application

```bash
python app.py
```

Open http://127.0.0.1:5000 in a browser. Register with a name, email and password of at least eight characters, or log in. Enter the eleven patient features in the dashboard, submit the prediction, review the result and open History to see saved predictions. Open the chatbot to ask general heart-health questions. Use fictional patient information for demonstrations. Log out when finished. Stop the server with Ctrl+C.

## 4. Research notebook

The accompanying `Fwd_AvinashDissertation_al_1609.ipynb` contains data exploration, model training, evaluation and explainable AI analysis. Open it in Google Colab. Upload the original `heart.csv` dataset to the working directory; this CSV is not included in the supplied files. Run the cells in order. The notebook installs XGBoost, LIME and SHAP and uses pandas, NumPy, Matplotlib, Seaborn, SciPy and scikit-learn. Use scikit-learn 1.6.1 when exporting a model for this application.

The notebook checks missing values and duplicates, visualises the dataset, performs a stratified 80/20 train-test split (random state 42), and compares XGBoost, Decision Tree and SVM using accuracy, precision, recall, F1-score, confusion matrices and ROC-AUC. The SVM uses an RBF kernel, one-hot encoding and numerical standardisation. LIME and SHAP explain the SVM predictions in the notebook; they are not implemented as live explanations in the Flask app. The final cell exports `svm_heart_disease_model.pkl`. Copy the exported file into the application directory if retraining is required. The supplied pickle already allows the app to run without retraining.

## Project structure

```text
heart_disease_web_app/
  app.py                         Flask routes, authentication, prediction, chatbot
  requirements.txt               Application dependencies
  svm_heart_disease_model.pkl     Saved SVM preprocessing and classifier pipeline
  heart_app.db                   SQLite users and prediction records
  .env                           Local configuration (keep private)
  .gitignore                     Git exclusions
  .idea/                         PyCharm project settings
  static/style.css               Interface styling
  templates/
    base.html                    Shared layout and navigation
    signup.html                  Registration
    login.html                   Login
    dashboard.html               Input form and dashboard
    result.html                  Prediction result
    history.html                 Saved predictions
    about.html                   Project information
    chatbot.html                 Chat interface
  README.md                      Setup and usage guide
```

## Troubleshooting

- Missing module: activate the virtual environment and reinstall requirements.
- Model loading error: confirm the pickle is present and scikit-learn is version 1.6.1.
- Gemini 401/403: check the API key, project permissions and billing.
- Gemini 404: select an available Gemini model in `.env`.
- Gemini 429: check quota and retry later.
- Port 5000 in use: stop the other local server before restarting.
- Missing dataset: obtain the original `heart.csv` before running the notebook.

## Dataset fields used by the model
Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope.

The categorical values match the standard 918-record Heart Disease dataset:
- Sex: M / F
- ChestPainType: TA / ATA / NAP / ASY
- FastingBS: 0 / 1
- RestingECG: Normal / ST / LVH
- ExerciseAngina: N / Y
- ST_Slope: Up / Flat / Down

## Before deployment
- Set a strong random `FLASK_SECRET_KEY` environment variable.
- Use HTTPS and a production WSGI server.
- Configure a persistent database and backups.
- Add CSRF protection, rate limiting, secure cookie settings, and privacy/security review.
- Add API usage limits and monitor costs. Never expose the API key to clients.

## Medical safety and research limitations
This is an academic research prototype, not a clinically validated diagnostic device. Its output is a model prediction based on a public dataset and may be inaccurate or biased. It does not estimate an individual's clinically established risk. It must not be used for diagnosis, treatment, or emergency triage. The AI chatbot is for general education only; it cannot diagnose, prescribe, or replace a healthcare professional. For personal medical advice, consult a qualified healthcare professional. For possible heart-attack or stroke symptoms, contact local emergency services immediately.

## Privacy notes
Chat messages and the short chat history are not written to the HeartWise SQLite database by this application. Chat content is sent to the Google Gemini API to generate responses and is subject to the applicable Google Gemini API data-use and retention terms. Avoid sending names, contact details, patient identifiers, or sensitive personal health information.

`heart_app.db` is created automatically on first run. The app uses the supplied `svm_heart_disease_model.pkl` file.

## Verification status

This guide is based on inspection of the supplied source code and notebook. The application and external API were not executed or tested for this documentation. The bundled database may contain existing records; do not distribute it without checking for personal information. Flask runs in debug mode locally and is not ready for public deployment.
