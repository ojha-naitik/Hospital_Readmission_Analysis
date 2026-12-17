# Hospital Readmission Prediction

A machine learning project that estimates the chance a diabetic patient comes back to hospital within 30 days of discharge. It has a trained model, a FastAPI backend, and a small website where you enter patient details and see the estimate.

Not for medical use. The model is only moderately accurate.

![Website](graphs/website.png)

## Data

The "Diabetes 130-US hospitals" dataset (1999–2008, about 100,000 hospital visits). After cleaning I kept 69,987 patients, one visit each. About 9% of them were readmitted within 30 days.

## What I did

1. **Cleaned the data** (`notebooks/1_data_cleaning.ipynb`): dropped patients who died or went to hospice, kept one visit per patient, grouped diagnosis codes into broad groups, and added a few features like number of drugs used and total prior visits.
2. **Explored it** (`notebooks/2_eda_analysis.ipynb`): charts are in `graphs/`.
3. **Trained models** (`notebooks/3_modelling.ipynb`): I compared five models. LightGBM scored best, so I tuned it.
4. **Built the app**: the backend loads the saved model and the frontend sends it patient details.

**Result:** ROC-AUC 0.65 on patients the model had not seen. It is better than guessing, but most patients it flags are not actually readmitted.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000 --app-dir backend
```

Then open http://127.0.0.1:8000 (API docs are at /docs).

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | check the server is up |
| GET | `/options` | dropdown values and allowed ranges |
| GET | `/metrics` | model scores shown on the page |
| POST | `/predict` | new prediction |
| GET | `/predictions` | all saved predictions |
| GET | `/predictions/{id}` | one saved prediction |
| PUT | `/predictions/{id}` | change inputs and re-predict |

Predictions are stored in memory, so they disappear when the server restarts. Any field you leave out of a request is filled with a typical value from the training data.

## Folders

```
backend/     app.py (API + serves the website)
frontend/    index.html, css/, js/
models/      saved model, encoder, scaler, metadata, app_assets.json
notebooks/   cleaning, EDA, modelling
data/        raw and processed data
graphs/      EDA charts
```

## Things to know

- The raw model score is not a real probability, because I trained with class weights. The API converts it to a realistic percentage using the test set, so the high-risk estimates are a bit rough.
- The model fits the training data much better than new data (ROC-AUC 0.87 vs 0.65), so it is overfitting.
- It uses race, gender and insurance type as inputs. I would remove these in a next version.

<!-- Add your own notes here: what was hardest, what you would try next. -->
