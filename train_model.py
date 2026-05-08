"""
Train the recommendation model and save it to disk.
Run this script ONCE before launching the Streamlit app.

Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

MODEL_DIR = 'model'

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # -- Step 1: Load & Clean --
    print("=" * 50)
    print("Step 1: Loading data...")
    df = pd.read_csv('ratings.csv')
    df.columns = ['user_id', 'prod_id', 'rating', 'timestamp']
    df.drop('timestamp', axis=1, inplace=True)
    print(f"  Raw shape: {df.shape}")

    # Keep users with >= 5 ratings and products with >= 5 ratings
    uc = df['user_id'].value_counts()
    df = df[df['user_id'].isin(uc[uc >= 5].index)]
    pc = df['prod_id'].value_counts()
    df = df[df['prod_id'].isin(pc[pc >= 5].index)].copy()
    print(f"  Filtered shape: {df.shape}")
    print(f"  Users: {df['user_id'].nunique()}, Products: {df['prod_id'].nunique()}")

    # Save cleaned data
    df.to_csv(os.path.join(MODEL_DIR, 'cleaned_data.csv'), index=False)
    print("  Cleaned data saved")

    # -- Step 2: Feature Engineering --
    print("\nStep 2: Engineering features...")
    le_user = LabelEncoder()
    le_prod = LabelEncoder()
    df['user_enc'] = le_user.fit_transform(df['user_id'])
    df['prod_enc'] = le_prod.fit_transform(df['prod_id'])

    df['user_avg'] = df.groupby('user_id')['rating'].transform('mean')
    df['prod_avg'] = df.groupby('prod_id')['rating'].transform('mean')
    df['user_count'] = df.groupby('user_id')['rating'].transform('count')
    df['prod_count'] = df.groupby('prod_id')['rating'].transform('count')

    # Save encoders
    joblib.dump(le_user, os.path.join(MODEL_DIR, 'le_user.pkl'))
    joblib.dump(le_prod, os.path.join(MODEL_DIR, 'le_prod.pkl'))
    print("  Label encoders saved")

    # Save product stats (needed for prediction)
    prod_stats = df.groupby('prod_id').agg(
        prod_enc=('prod_enc', 'first'),
        prod_avg=('prod_avg', 'first'),
        prod_count=('prod_count', 'first')
    )
    prod_stats.to_csv(os.path.join(MODEL_DIR, 'prod_stats.csv'))

    user_stats = df.groupby('user_id').agg(
        user_enc=('user_enc', 'first'),
        user_avg=('user_avg', 'first'),
        user_count=('user_count', 'first')
    )
    user_stats.to_csv(os.path.join(MODEL_DIR, 'user_stats.csv'))
    print("  User & product stats saved")

    # -- Step 3: Train Model --
    print("\nStep 3: Training Random Forest model...")
    features = ['user_enc', 'prod_enc', 'user_avg', 'prod_avg', 'user_count', 'prod_count']
    X = df[features]
    y = df['rating']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    model = RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    # -- Step 4: Evaluate --
    print("\nStep 4: Evaluating model...")
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"  MAE:  {mae:.4f}")
    print(f"  R2:   {r2:.4f}")

    # -- Step 5: Save Model & Metrics --
    joblib.dump(model, os.path.join(MODEL_DIR, 'rf_model.pkl'))
    joblib.dump({'mae': mae, 'r2': r2}, os.path.join(MODEL_DIR, 'metrics.pkl'))
    print(f"\n[DONE] Model saved to {MODEL_DIR}/rf_model.pkl")
    print(f"[DONE] Metrics saved to {MODEL_DIR}/metrics.pkl")

    print("\n" + "=" * 50)
    print("All artifacts saved. You can now run:")
    print("  streamlit run streamlit_app.py")
    print("=" * 50)

if __name__ == '__main__':
    main()
