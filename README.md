# EduPredict — Student Academic Performance Predictor

University Project 2: an end-to-end scikit-learn regression pipeline, five-fold cross-validated hyperparameter search, held-out test evaluation, local Streamlit UI and a static Vercel inference website.

## Quick start (Windows PowerShell, in the extracted folder)

Use a Python 3.11–3.14 version supported by scikit-learn 1.8.0; Python 3.12/3.13 recommended. Do not specify 3.12 if it is not installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors), extract its CSV and name it `data/StudentPerformanceFactors.csv`. Expected source: 6,607 rows, 20 columns. No raw dataset is bundled; network access in the development environment was blocked. Review the source license before redistribution. The raw CSV is ignored by Git by default. The project uses 16 of 19 available features: Gender, Family_Income and Learning_Disabilities are deliberately omitted. The source appears to be simulated; no claim of validity for real-world educational decisions is made. The original target scale is retained, including scores above 100 if present; predictions are not clipped.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Training writes `artifacts/pipeline.joblib`, `artifacts/report.json`, `web/model.json` and `web/report.json`. Actual metrics appear only after training. Keep the four files when uploading. Only load joblib artifacts you trust. For the local Streamlit dashboard visit http://localhost:8501. For Vercel-compatible local testing, open another terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --directory web
```

Open http://localhost:8000. The browser uses the fitted imputer values, scale, one-hot categories and selected estimator exported from the trained Python pipeline; it does not train a second model and does not use a score heuristic. No server, API keys or credentials are required. Inputs stay in the browser. The reported test metrics refer to the original Python pipeline; parity tests compare the browser implementation to Python.

## Pipeline

1. `schema.py` defines six numeric and ten categorical inputs. `train.py` reads CSV, strips strings, converts numeric values, drops missing target rows and exact duplicates after feature selection. Missing feature values remain for imputation.
2. Split 80/20 with seed 42. Training data only feeds exploratory plots, fitting, and selection. EDA includes score distribution, correlations, motivation groups and descriptive statistics. Correlation does not establish causation.
3. `ColumnTransformer` applies median imputation and StandardScaler to numeric data; most-frequent imputation and OneHotEncoder to categorical data. The first category is dropped; unknown categories are encoded as all zeros. Preprocessing fits inside each CV fold to avoid leakage.
4. `GridSearchCV` searches 9 configurations across LinearRegression, RandomForestRegressor and GradientBoostingRegressor (45 CV fits, plus refit). Five-fold shuffled KFold, seed 42. The scoring function is negative RMSE because sklearn maximizes scores.
5. Best CV model is refitted on the full training set. Only this winner is scored on the untouched test set with MAE, MSE, RMSE, R² and compared with a train-mean baseline. All candidate comparisons use CV, not test scores.
6. `export_web.py` serializes the fitted pipeline to JSON. `web/predict.js` implements the equivalent calculations, including float32 tree input conversion and exact learned thresholds. `app.py` uses the Python Pipeline directly. `web/dashboard.js` displays the results and generates a prediction form from the training ranges/categories.

## GitHub and Vercel

Create an empty public GitHub repository `edupredict-ml-pipeline` (if public submission is permitted). From the project root:

```powershell
git init
git add .
git status
git commit -m "Complete EduPredict sklearn ML pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/edupredict-ml-pipeline.git
git push -u origin main
```

Check that the four generated model/report files are staged; never commit .venv, raw CSV without permission, secrets or the demo folder. If a remote already exists or is nonempty, inspect it before changing history; never force push just to solve an error.

Go to https://vercel.com/new, import the GitHub repository. Select Root Directory `web`, Framework Preset `Other`, no build command, Output Directory `.`, no environment variables. `web/vercel.json` records the static build settings. Deploy and open the assigned `.vercel.app` URL in an incognito window. Test predictions and compare with local Streamlit using identical inputs. Submit actual GitHub and Vercel URLs. The online site is a static inference app, whereas the original local application is Streamlit; both are included to match the submitted description. If your teacher requires the online app itself to be Streamlit, confirm whether this dual frontend is accepted or additionally publish the Streamlit app on Streamlit Community Cloud.

## Software testing (not a substitute for dataset training)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Node.js is optional for running three Python-to-JavaScript parity tests (they skip if Node is absent). The tests cover cleaning, training, export and parity for all three estimator families. `python train.py --demo` runs isolated generated fixture data under `demo/`; the local app offers an explicitly labeled fixture mode. The public website rejects demo artifacts. Never submit fixture metrics as project results.

## Sources
- https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
- https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- https://scikit-learn.org/stable/common_pitfalls.html
- https://vercel.com/docs/builds/configure-a-build
