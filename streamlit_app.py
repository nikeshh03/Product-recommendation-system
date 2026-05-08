import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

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

# ─── Data Loading ───
@st.cache_data
def load_and_clean():
    df = pd.read_csv('ratings.csv')
    df.columns = ['user_id', 'prod_id', 'rating', 'timestamp']
    df.drop('timestamp', axis=1, inplace=True)
    uc = df['user_id'].value_counts()
    df = df[df['user_id'].isin(uc[uc >= 50].index)]
    pc = df['prod_id'].value_counts()
    df = df[df['prod_id'].isin(pc[pc >= 5].index)].copy()
    return df

@st.cache_data
def build_user_item(df):
    ui = df.pivot_table(index='user_id', columns='prod_id', values='rating', fill_value=0)
    sim = cosine_similarity(ui)
    sim_df = pd.DataFrame(sim, index=ui.index, columns=ui.index)
    return ui, sim_df

def recommend(user_id, ui, sim_df, n=2):
    if user_id not in sim_df.index:
        return pd.DataFrame()
    top_sim = sim_df[user_id].sort_values(ascending=False).iloc[1:11]
    rated = ui.loc[user_id]
    unrated = rated[rated == 0].index
    scores = {}
    for p in unrated:
        s, w = 0.0, 0.0
        for su, sv in top_sim.items():
            if ui.loc[su, p] > 0:
                s += sv * ui.loc[su, p]
                w += sv
        if w > 0:
            scores[p] = s / w
    recs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    return pd.DataFrame(recs, columns=['Product ID', 'Predicted Rating'])

# ─── Load data ───
df = load_and_clean()

st.markdown("# 🎯 Product Recommendation Engine")
st.markdown("*Enter a User ID to get the **2 best product recommendations** via cosine similarity collaborative filtering*")

with st.spinner("Building user-item matrix & computing similarity..."):
    ui, sim_df = build_user_item(df)

all_users = list(ui.index)

st.markdown("---")

# ── Input Section ──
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

# Show sample user IDs for reference
with st.expander("📋 Browse valid User IDs (first 50)"):
    st.code("\n".join(all_users[:50]), language=None)

# ── Prediction Results ──
if predict_clicked:
    if user_input not in sim_df.index:
        st.error(f"❌ User ID **{user_input}** not found in the dataset. Please enter a valid user ID.")
    else:
        with st.spinner("Computing recommendations..."):
            recs = recommend(user_input, ui, sim_df, n=2)

        if not recs.empty:
            st.markdown("---")
            st.success(f"✅ Top 2 recommended products for **{user_input}**")

            # Product cards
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

            # Bar chart
            fig = px.bar(
                recs, x='Product ID', y='Predicted Rating',
                color='Predicted Rating', color_continuous_scale='Viridis',
                title="Predicted Ratings for Top 2 Products",
                text=recs['Predicted Rating'].round(2)
            )
            fig.update_traces(textposition='outside')
            fig.update_layout(
                template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', yaxis_range=[0, 5.5],
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No recommendations could be generated for this user.")

        # ── User's Rating History ──
        st.markdown("---")
        st.markdown(f"### 📜 Rating History for **{user_input}**")
        user_ratings = df[df['user_id'] == user_input][['prod_id', 'rating']].sort_values('rating', ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Products Rated", len(user_ratings))
        c2.metric("Average Rating", f"{user_ratings['rating'].mean():.2f}")
        c3.metric("Most Given Rating", int(user_ratings['rating'].mode().iloc[0]))
        st.dataframe(user_ratings.head(20).reset_index(drop=True), use_container_width=True)

        # ── Similar Users ──
        st.markdown(f"### 👥 Top 10 Most Similar Users")
        top_similar = sim_df[user_input].sort_values(ascending=False).iloc[1:11]
        fig = px.bar(
            x=top_similar.index, y=top_similar.values,
            color=top_similar.values, color_continuous_scale='Plasma',
            title=f"Cosine Similarity — Users Most Similar to {user_input}"
        )
        fig.update_layout(
            template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis_title="User ID", yaxis_title="Cosine Similarity"
        )
        st.plotly_chart(fig, use_container_width=True)
