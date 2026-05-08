import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import warnings
warnings.filterwarnings('ignore')

MODEL_DIR = 'model'

# ─── Page Config ───
st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

.metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px; padding: 24px;
    backdrop-filter: blur(10px);
    transition: transform 0.3s, box-shadow 0.3s;
    text-align: center;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(99,102,241,0.2);
}
.metric-card h2 { color: #a78bfa; margin: 0 0 4px 0; font-size: 2rem; }
.metric-card p { color: #94a3b8; margin: 0; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; }

div[data-testid="stMarkdownContainer"] h1 { color: #e2e8f0; }
div[data-testid="stMarkdownContainer"] h2, h3 { color: #c4b5fd; }
</style>
""", unsafe_allow_html=True)

# ─── Load saved model artifacts ───
@st.cache_resource
def load_model():
    model = joblib.load(f'{MODEL_DIR}/rf_model.pkl')
    le_user = joblib.load(f'{MODEL_DIR}/le_user.pkl')
    le_prod = joblib.load(f'{MODEL_DIR}/le_prod.pkl')
    metrics = joblib.load(f'{MODEL_DIR}/metrics.pkl')
    return model, le_user, le_prod, metrics

@st.cache_data
def load_data():
    df = pd.read_csv(f'{MODEL_DIR}/cleaned_data.csv')
    prod_stats = pd.read_csv(f'{MODEL_DIR}/prod_stats.csv', index_col=0)
    user_stats = pd.read_csv(f'{MODEL_DIR}/user_stats.csv', index_col=0)
    return df, prod_stats, user_stats

# ─── Recommendation function ───
def recommend_products(user_id, model, le_user, df, prod_stats, user_stats, n=2):
    """Use the saved Random Forest model to predict ratings for unrated products."""
    if user_id not in user_stats.index:
        return pd.DataFrame()

    user_info = user_stats.loc[user_id]
    rated_products = set(df[df['user_id'] == user_id]['prod_id'])
    unrated = prod_stats[~prod_stats.index.isin(rated_products)].copy()

    if unrated.empty:
        return pd.DataFrame()

    unrated['user_enc'] = user_info['user_enc']
    unrated['user_avg'] = user_info['user_avg']
    unrated['user_count'] = user_info['user_count']

    features = ['user_enc', 'prod_enc', 'user_avg', 'prod_avg', 'user_count', 'prod_count']
    predictions = model.predict(unrated[features])
    predictions = np.clip(predictions, 1, 5)

    unrated['predicted_rating'] = predictions
    top = unrated.nlargest(n, 'predicted_rating')

    return pd.DataFrame({
        'Product ID': top.index,
        'Predicted Rating': top['predicted_rating'].values
    })

# ─── Load everything ───
model, le_user, le_prod, metrics = load_model()
df, prod_stats, user_stats = load_data()
all_users = sorted(user_stats.index.tolist())

# ─── UI ───
st.markdown("# 🎯 Product Recommendation Engine")
st.markdown("*Enter a User ID → a pre-trained **Random Forest ML model** predicts the 2 best products*")

# Model metrics
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="metric-card"><h2>Random Forest</h2><p>ML MODEL (PRE-TRAINED)</p></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><h2>{metrics["mae"]:.3f}</h2><p>MEAN ABSOLUTE ERROR</p></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><h2>{metrics["r2"]:.3f}</h2><p>R² SCORE</p></div>', unsafe_allow_html=True)

st.markdown("---")

# Input
st.markdown("### 🔎 Predict Best Products for a User")
col_input, col_btn = st.columns([3, 1])
with col_input:
    user_input = st.text_input(
        "Enter User ID",
        value=all_users[0],
        placeholder="e.g. A2CX7LUOHB2NDG",
        help="Type or paste any user ID from the dataset"
    )
with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🚀 Recommend Top 2 Products", use_container_width=True)

with st.expander("📋 Browse valid User IDs (first 50)"):
    st.code("\n".join(all_users[:50]), language=None)

# Results
if predict_clicked:
    if user_input not in user_stats.index:
        st.error(f"❌ User ID **{user_input}** not found. Please enter a valid user ID.")
    else:
        with st.spinner("🧠 Model predicting..."):
            recs = recommend_products(user_input, model, le_user, df, prod_stats, user_stats, n=2)

        if not recs.empty:
            st.markdown("---")
            st.success(f"✅ Top 2 ML-predicted products for **{user_input}**")

            c1, c2 = st.columns(2)
            for i, (col, row) in enumerate(zip([c1, c2], recs.itertuples())):
                rank = i + 1
                stars = "⭐" * round(row._2)
                col.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {'#6366f1' if rank == 1 else '#8b5cf6'};">
                    <p style="color: #6366f1; font-size: 0.75rem;">RANK #{rank}</p>
                    <h2 style="font-size: 1.4rem; color: #e2e8f0;">{row._1}</h2>
                    <p style="font-size: 1.1rem; color: #a78bfa; margin-top: 8px;">
                        Predicted Rating: <strong>{row._2:.2f}</strong> {stars}
                    </p>
                </div>
                """, unsafe_allow_html=True)

            fig = px.bar(
                recs, x='Product ID', y='Predicted Rating',
                color='Predicted Rating', color_continuous_scale='Viridis',
                title="ML Model — Predicted Ratings for Top 2 Products",
                text=recs['Predicted Rating'].round(2)
            )
            fig.update_traces(textposition='outside')
            fig.update_layout(
                template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', yaxis_range=[0, 5.5], height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No recommendations could be generated for this user.")

        # User's rating history
        st.markdown("---")
        st.markdown(f"### 📜 Rating History for **{user_input}**")
        user_ratings = df[df['user_id'] == user_input][['prod_id', 'rating']].sort_values('rating', ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Products Rated", len(user_ratings))
        c2.metric("Average Rating", f"{user_ratings['rating'].mean():.2f}")
        c3.metric("Most Given Rating", int(user_ratings['rating'].mode().iloc[0]))
        st.dataframe(user_ratings.head(20).reset_index(drop=True), use_container_width=True)
