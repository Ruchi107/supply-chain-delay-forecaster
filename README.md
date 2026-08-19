# 📦 Supply Chain Delay & Inventory Risk Forecaster

Predicts delivery delays using the **DataCo Smart Supply Chain** dataset (180K+ orders)
to help flag high-risk shipments before they arrive late.

**🔗 Live Demo:** [supply-chain-delay-forecaster.streamlit.app](https://supply-chain-delay-forecaster-hly5jzn4dge95q7uxaptnq.streamlit.app/)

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
supply-chain-project/
├── eda.py # Exploratory data analysis
├── train_model.py # Preprocessing, tuning, model comparison, saving
├── app.py # Streamlit web app
├── requirements.txt
└── README.md


## How to Run Locally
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
| Heuristic Baseline | 2.637 | 1.424 | 0.000 |
| Ridge Regression (alpha=0.1) | 0.860 | 0.775 | 0.674 |
| **Random Forest** (max_depth=3, n_estimators=100) | **0.588** | **0.563** | **0.777** |

Random Forest reduced MSE by ~77.7% over the heuristic baseline and outperformed Ridge Regression, indicating non-linear relationships between order features and delivery delay that the tree-based model captures better.

Supply Chain Delay & Inventory Risk Forecaster | Python, scikit-learn, Streamlit

Built an end-to-end ML pipeline predicting delivery delays on 180K+ order records,
comparing Ridge Regression and Random Forest against a heuristic baseline
(77.7% MSE reduction) using GridSearchCV for hyperparameter tuning
Deployed as a live interactive Streamlit web app enabling real-time delay risk
prediction from order features