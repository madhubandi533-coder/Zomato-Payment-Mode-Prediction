# Zomato Payment Mode Prediction

## Table of Contents
- [Project Overview](#project-overview)
- [Data Sources](#data-sources)
- [Tools](#tools)
- [Key Insights and Results](#key-insights-and-results)
- [Recommendations](#recommendations)
- [Limitations](#limitations)
- [How to Run](#how-to-run)

## Project Overview
Built a binary classification model to predict whether a Zomato customer 
will pay via COD or Online Payment using restaurant and order-level features. 
Addressed an 84:16 class imbalance using class_weight='balanced' and built 
an end-to-end sklearn Pipeline to prevent data leakage. Compared Logistic 
Regression and Random Forest, achieving F1-score of 0.63 and 83% accuracy 
on the tuned model.

## Data Sources
- **Dataset:** Synthetic Zomato Payment Dataset
- **Size:** 600 rows × 13 columns
- **Target variable:** Payment_Mode (COD = 0, Online = 1)
- **Class split:** 84% COD (505 rows) vs 16% Online (95 rows)

## Tools
- Python – Core programming language
- Jupyter Notebook – Development and analysis environment
- Pandas – Data manipulation and EDA
- NumPy – Numerical computations
- Matplotlib – Data visualization and plotting
- Seaborn – Statistical visualizations (heatmaps, boxplots, distributions)
- Scikit-learn – Pipelines, preprocessing, ML models, and evaluation metrics

## Key Insights and Results
- Dataset had severe class imbalance: 84% COD vs 16% Online
- Handled imbalance using class_weight='balanced' — no oversampling needed
- Random Forest outperformed Logistic Regression on F1 score
- **Final model: Random Forest (tuned via RandomizedSearchCV)**
  - Accuracy : 83.33%
  - F1 Score : 0.63
  - Precision : 0.49
  - Recall : 0.89
- Rating (r = 0.41) is the strongest predictor of online payment preference
- Online payers have 23% higher average order value (₹1,599 vs ₹1,302 COD)
- Online payers receive lower average discounts (26.9% vs 30.3% for COD)
- Hyperparameter tuning done via RandomizedSearchCV (5-fold CV, F1 scoring)

## Recommendations
- Restaurants with higher ratings attract more online payments — improving 
  service quality can shift customers from COD to online
- High-value orders (above ₹1,500) are more likely to be paid online — 
  target these customers with online-only cashback offers
- Enable online ordering for restaurants that currently don't offer it — 
  Online_Order_Available is a top predictor of payment mode
- Lower discounts for online payers suggests loyalty — focus retention 
  efforts on this segment rather than discount-heavy campaigns

## Limitations
- Dataset is synthetic with only 600 rows — results may not generalise 
  to real Zomato transaction data at scale
- Only 95 Online payment samples — model is trained on limited positive 
  class examples despite balancing
- No temporal data available — cannot analyse payment trends over time
- Location and Cuisine are encoded but may need target encoding for 
  better performance on larger datasets
- Model predicts at transaction level only — no user history or 
  session context used

## How to Run

1. Clone the repository
git clone https://github.com/madhubandi533/zomato-payment-prediction.git

2. Install dependencies
pip install -r requirements.txt

3. Add the dataset
   - Place `zomato_payment_dataset.csv` in the `data/` folder
   - (Dataset not included — provided during course)

4. Open the notebook
jupyter notebook notebooks/zomato_payment_prediction.ipynb

5. Run the notebook
   - Click: `Kernel → Restart & Run All`
