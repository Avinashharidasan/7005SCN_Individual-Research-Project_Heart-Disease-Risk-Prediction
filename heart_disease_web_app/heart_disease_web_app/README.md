# HeartWise — Heart Disease Risk Prediction Research Prototype

A Flask web application using the supplied trained SVM pipeline. It includes account registration/login, a prediction dashboard, saved prediction history, an About page, and an **OpenAI API-powered educational heart-health chatbot**.

## Important model compatibility note
The supplied pickle was created with scikit-learn 1.6.1. This project pins `scikit-learn==1.6.1` because scikit-learn pickle files are version-sensitive. Do not load this pickle from an untrusted source.

## Features
- Sign up and login (passwords stored as salted hashes)
- SVM predictions using the complete saved preprocessing + classifier pipeline
- Estimated positive-class probability chart
- Per-user prediction history
- Dashboard summary and history chart
- About page
- Generative AI chatbot using the OpenAI Responses API; short conversation context is maintained in the browser while the chat page is open

## 1. Create an OpenAI API key
1. Sign in to the OpenAI API platform: https://platform.openai.com/.
2. Open the API keys page: https://platform.openai.com/api-keys.
3. Create a new secret key and copy it somewhere secure. You may not be able to view the full key again.
4. Check that API billing/credits and usage limits are configured for your API account.

**Important:** ChatGPT subscriptions and API usage are billed separately. API requests may incur charges according to the selected model's current pricing. Never share your key, put it in frontend JavaScript/HTML, or commit it to GitHub.

## 2. Install the application (Windows / PyCharm)
1. Extract the ZIP.
2. Install Python 3.10 or 3.11 (Python 3.11 is recommended for compatibility).
3. Open the extracted `heart_disease_web_app` folder in PyCharm.
4. If PyCharm asks for an interpreter, create a project virtual environment (`.venv`) using Python 3.11.
5. Open the PyCharm Terminal and run:

   ```bat
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   If `python` is not recognized on Windows, try `py -3.11 -m pip install -r requirements.txt`.

## 3. Set the API key in Windows
Use the Windows PowerShell terminal (not the Python console). Replace the example value with your own key:

```powershell
setx OPENAI_API_KEY "your_real_api_key_here"
```

Optionally choose a different API model (default is `gpt-5-mini`):

```powershell
setx OPENAI_MODEL "gpt-5-mini"
```

Close and reopen PyCharm (or at least close and reopen its Terminal) so Windows passes the new environment variable to it. Do not paste your API key into the chatbot, source code, screenshots, or messages. The app reads the key on the Flask server only.

For a one-terminal temporary setting instead, PowerShell supports:

```powershell
$env:OPENAI_API_KEY="your_real_api_key_here"
python app.py
```

## 4. Run HeartWise
In the PyCharm Terminal, from the project folder with the virtual environment activated:

```bat
python app.py
```

Open http://127.0.0.1:5000, sign up or log in, then open **Heart Health Chat** from the navigation. Ask a few related questions to test conversational context.

## Run locally (macOS / Linux)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export OPENAI_API_KEY="your_real_api_key_here"
# Optional: export OPENAI_MODEL="gpt-5-mini"
python app.py
```
Then visit http://127.0.0.1:5000.

## Troubleshooting
- **“AI assistant is not configured yet”**: set `OPENAI_API_KEY`, then restart PyCharm/Terminal and the Flask app.
- **Authentication / invalid API key error**: create a valid key in the API platform and set it in the environment again. Do not include extra spaces or quotes inside the key itself.
- **Quota, billing, or rate-limit error**: check API billing, project limits, and usage in the OpenAI API platform. A ChatGPT plan does not automatically provide API credit.
- **Model not found / unavailable**: set `OPENAI_MODEL` to a model enabled for your API project. The default is `gpt-5-mini`.
- **`No module named openai`**: activate the project's `.venv` and run `python -m pip install -r requirements.txt`.
- The API requires an active internet connection.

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
Chat messages and the short chat history are not written to the HeartWise SQLite database by this application. Chat content is sent to the OpenAI API to generate responses and is subject to the applicable OpenAI API data-use and retention terms. Avoid sending names, contact details, patient identifiers, or sensitive personal health information.

`heart_app.db` is created automatically on first run. The app uses the supplied `svm_heart_disease_model.pkl` file.
