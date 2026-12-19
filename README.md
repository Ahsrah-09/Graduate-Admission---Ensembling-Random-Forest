# Graduate Admission Prediction with Random Forest

Predict a student's **chance of admission** (0 to 1) to a graduate programme from GRE, TOEFL, university rating, SOP, LOR, CGPA and research experience. The project compares Random Forest, Linear Regression and Decision Tree regressors and serves the Random Forest through a Streamlit app.

## Results

Held-out test set: 100 students (20% split, `random_state=0`). Lower error is better.

| Model | Test RMSE | Test MSE |
|---|---|---|
| Linear Regression | 0.0639 | 0.00408 |
| Random Forest | 0.0660 | 0.00435 |
| Decision Tree | 0.0826 | 0.00683 |

(Notebook results. The Random Forest and Decision Tree are not seeded, so these two change slightly each run.)

**Linear regression is as good as, or better than, the Random Forest here.** With a fixed seed the Random Forest reaches RMSE 0.0647, MAE 0.044 and R² 0.76 against 0.0639, 0.048 and 0.77 for Linear Regression. 5-fold cross-validation agrees: R² 0.81 (Linear Regression), 0.78 (Random Forest), 0.56 (Decision Tree). The single tree is clearly worst, which shows why averaging many trees helps, but on this small, almost linear dataset the ensemble gives no gain. MAE, R² and cross-validation are extra checks computed by re-running the notebook's split and models.

**Feature importance (Random Forest):** CGPA 78.5%, GRE 10.3%, TOEFL 3.3%, LOR 2.9%, SOP 2.7%, university rating 1.3%, research 0.9%. CGPA alone carries most of the signal.

## Dataset

`graduate_admission.csv`: 500 applicants, no missing values.

| Column | Range |
|---|---|
| GRE Score | 290 to 340 |
| TOEFL Score | 92 to 120 |
| University Rating | 1 to 5 |
| SOP, LOR (strength) | 1 to 5 |
| CGPA | 6.80 to 9.92 |
| Research | 0 or 1 |
| Chance of Admit (target) | 0.34 to 0.97 |

`Unnamed: 0` and `Serial No.` are dropped. Two column names have trailing spaces in the file (`LOR `, `Chance of Admit `).

## Approach

1. Load the CSV and drop the two index columns.
2. Split 80/20: 400 training and 100 test rows.
3. Train `RandomForestRegressor`, `LinearRegression` and `DecisionTreeRegressor`.
4. Compare MSE and RMSE on the test set.
5. Save the Random Forest with `joblib` and serve it with Streamlit.

## Getting started

```bash
git clone https://github.com/<your-username>/graduate-admission-prediction.git
cd graduate-admission-prediction
pip install -r requirements.txt
jupyter notebook "Machine_learning6(Ensembling_Random_Forest).ipynb"
```

Run the app (the trained model file is not stored in the repo):

```bash
python train_model.py        # creates model.joblib
streamlit run app.py
```

## Project structure

```
.
├── Machine_learning6(Ensembling_Random_Forest).ipynb
├── graduate_admission.csv
├── train_model.py
├── app.py
├── Project_Report.pdf
├── assets/
│   ├── feature_importance.png
│   └── model_comparison.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Security note

The original notebook contains an ngrok authtoken in plain text. **Delete that cell's output and token before pushing the notebook to GitHub, and revoke the token** in your ngrok dashboard. Never commit credentials.

## Limitations

- 500 rows and one split; scores vary by seed and split.
- Predictions are only meaningful inside the training ranges above.
- The data describes past applicants and ignores factors such as essays' quality, funding and programme competitiveness.

## Tech stack

Python · pandas · NumPy · scikit-learn · joblib · Streamlit · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
