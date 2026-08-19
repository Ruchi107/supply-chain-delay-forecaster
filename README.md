# 📦 Supply Chain Delay & Inventory Risk Forecaster

Predicts delivery delays using the **DataCo Smart Supply Chain** dataset (180K+ orders)
to help flag high-risk shipments before they arrive late.

## Highlights
- Compared **Ridge Regression** vs **Random Forest** vs a heuristic baseline
- Hyperparameter tuning via **GridSearchCV** (5-fold cross-validation)
- Feature importance analysis to interpret what drives delivery delays
- Deployed as an interactive **Streamlit** web app for real-time risk prediction

## Tech Stack
Python, scikit-learn, pandas, numpy, matplotlib, Streamlit

## Dataset
[DataCo Smart Supply Chain for Big Data Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) (Kaggle)

## Project Structure
```
supply-chain-project/
├── eda.py                    # Exploratory data analysis
├── train_model.py            # Preprocessing, tuning, model comparison, saving
├── app.py                    # Streamlit web app
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt

# 1. Download supply_chain.csv from the Kaggle link above and place it in this folder

# 2. (Optional) Explore the data
python eda.py

# 3. Train and compare models
python train_model.py

# 4. Launch the web app
streamlit run app.py
```

## Results
| Model | MSE | MAE | R² |
|---|---|---|---|
| Heuristic Baseline | _fill from validation_tracking.csv_ | | |
| Ridge Regression | | | |
| Random Forest | | | |

*(Run `train_model.py` and copy the printed table here.)*

## Live Demo
Deploy for free on [Streamlit Community Cloud](https://share.streamlit.io) and link it here.

## Resume Bullet
```
Supply Chain Delay & Inventory Risk Forecaster | Python, scikit-learn, Streamlit
• Built an end-to-end ML pipeline predicting delivery delays on 180K+ order records,
  comparing Ridge Regression and Random Forest against a heuristic baseline
  using GridSearchCV for hyperparameter tuning
• Deployed as an interactive Streamlit web app enabling real-time delay risk
  prediction from order features
```