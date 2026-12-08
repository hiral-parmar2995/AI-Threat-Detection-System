import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AI Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS — Dark cybersecurity theme
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #e0e6f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1120;
    border-right: 1px solid #1e3a5f;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #0d1120 0%, #0a1628 100%);
    border: 1px solid #1a4a7a;
    border-radius: 12px;
    padding: 30px 40px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d4ff, #0066ff, #00d4ff);
}
.main-header h1 {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 2.2rem;
    margin: 0;
    letter-spacing: 2px;
}
.main-header p {
    color: #7a9bb5;
    margin: 6px 0 0 0;
    font-size: 1rem;
}

/* Metric cards */
.metric-card {
    background: #0d1829;
    border: 1px solid #1a3a5c;
    border-radius: 10px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.3s;
}
.metric-card:hover { border-color: #00d4ff; }
.metric-card .value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2rem;
    color: #00d4ff;
    font-weight: bold;
}
.metric-card .label {
    color: #7a9bb5;
    font-size: 0.85rem;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Section headers */
.section-title {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 1.1rem;
    border-bottom: 1px solid #1a3a5c;
    padding-bottom: 8px;
    margin: 20px 0 16px 0;
    letter-spacing: 1px;
}

/* Result boxes */
.result-normal {
    background: #0a2a1a;
    border: 2px solid #00cc66;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}
.result-attack {
    background: #2a0a0a;
    border: 2px solid #ff3333;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}
.result-normal h2 { color: #00cc66; font-family: 'Share Tech Mono', monospace; }
.result-attack h2 { color: #ff3333; font-family: 'Share Tech Mono', monospace; }

/* Model result cards */
.model-card {
    background: #0d1829;
    border: 1px solid #1a3a5c;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
.model-card h4 {
    color: #00d4ff;
    font-family: 'Share Tech Mono', monospace;
    margin: 0 0 8px 0;
    font-size: 1rem;
}

/* Attack type badge */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 2px;
}
.badge-normal  { background: #0a3a1a; color: #00cc66; border: 1px solid #00cc66; }
.badge-ddos    { background: #3a0a0a; color: #ff5555; border: 1px solid #ff5555; }
.badge-scan    { background: #3a2a0a; color: #ffaa00; border: 1px solid #ffaa00; }
.badge-brute   { background: #2a0a3a; color: #cc55ff; border: 1px solid #cc55ff; }
.badge-web     { background: #0a2a3a; color: #55aaff; border: 1px solid #55aaff; }

/* Streamlit overrides */
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: #7a9bb5 !important;
    font-size: 0.85rem !important;
}
div[data-testid="stMetricValue"] {
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <div style='font-size:2.5rem;'>🛡️</div>
        <div style='font-family: Share Tech Mono, monospace; color: #00d4ff; font-size:1rem; letter-spacing:2px;'>AI THREAT</div>
        <div style='font-family: Share Tech Mono, monospace; color: #00d4ff; font-size:1rem; letter-spacing:2px;'>DETECTION</div>
        <div style='color: #3a5a7a; font-size:0.75rem; margin-top:4px;'>CICIDS-2017 Dataset</div>
    </div>
    <hr style='border-color:#1a3a5c; margin: 10px 0 20px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATE",
        ["📊 Dataset Overview", "📈 EDA Charts", "🤖 Model Results", "🔍 Live Prediction"],
        label_visibility="visible"
    )

    st.markdown("""
    <hr style='border-color:#1a3a5c; margin: 20px 0 10px 0;'>
    <div style='color:#3a5a7a; font-size:0.75rem; text-align:center;'>
        MCA-IT Final Year Project<br>
        AI Threat Detection System
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# LOAD DATA (cached)
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    # Try to load from common paths
    paths = [
        'CICIDS2017_LABELED.csv',
        'data/CICIDS2017_LABELED.csv',
        os.path.expanduser('~/CICIDS2017_LABELED.csv')
    ]
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p, low_memory=False)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            return df

    # If no file found — generate demo data
    np.random.seed(42)
    n = 5000
    attack_types = ['Normal Traffic', 'DDoS', 'Port Scanning', 'Brute Force', 'Web Attacks']
    weights      = [0.78, 0.12, 0.08, 0.01, 0.01]
    labels       = np.random.choice(attack_types, size=n, p=weights)
    data = {
        'Flow Duration':              np.abs(np.random.exponential(500000, n)),
        'Total Fwd Packets':          np.random.poisson(10, n),
        'Total Bwd Packets':          np.random.poisson(8, n),
        'Total Length of Fwd Packets':np.abs(np.random.normal(500, 300, n)),
        'Fwd Packet Length Max':      np.abs(np.random.normal(200, 150, n)),
        'Fwd Packet Length Mean':     np.abs(np.random.normal(80, 60, n)),
        'Bwd Packet Length Max':      np.abs(np.random.normal(300, 200, n)),
        'Flow Bytes/s':               np.abs(np.random.exponential(10000, n)),
        'Flow Packets/s':             np.abs(np.random.exponential(100, n)),
        'Flow IAT Mean':              np.abs(np.random.exponential(50000, n)),
        'Attack Type': labels,
        'Binary_Label': [0 if l == 'Normal Traffic' else 1 for l in labels],
        'Multi_Label':  [attack_types.index(l) for l in labels]
    }
    return pd.DataFrame(data)

df = load_data()
is_demo = 'Flow Bytes/s' in df.columns and len(df) <= 5000

# ─────────────────────────────────────────
# MODEL RESULTS (from your Notebook 3)
# ─────────────────────────────────────────
model_results = {
    'Random Forest':   {'Accuracy': 99.96, 'F1': 0.9996, 'Type': 'Supervised',  'Color': '#aaaaaa'},
    'LightGBM':        {'Accuracy': 99.98, 'F1': 0.9998, 'Type': 'Supervised',  'Color': '#00aaff'},
    'Isolation Forest':{'Accuracy': 65.14, 'F1': 0.6512, 'Type': 'Unsupervised','Color': '#ffaa00'},
    'TabNet':          {'Accuracy': 98.03, 'F1': 0.9802, 'Type': 'Deep Learning','Color': '#00cc66'},
    'Autoencoder':     {'Accuracy': 81.17, 'F1': 0.7863, 'Type': 'Deep Learning','Color': '#cc55ff'},
}

attack_labels = {0: 'Normal Traffic', 1: 'DDoS', 2: 'Port Scanning', 3: 'Brute Force', 4: 'Web Attacks'}


# ═══════════════════════════════════════════════════════
# PAGE 1 — DATASET OVERVIEW
# ═══════════════════════════════════════════════════════
if page == "📊 Dataset Overview":

    st.markdown("""
    <div class='main-header'>
        <h1>🛡️ AI THREAT DETECTION SYSTEM</h1>
        <p>Network Intrusion Detection using Machine Learning & Deep Learning | CICIDS-2017</p>
    </div>
    """, unsafe_allow_html=True)

    if is_demo:
        st.warning("⚠️ Demo mode — place CICIDS2017_LABELED.csv in the same folder as app.py to load real data.")

    # Top metrics
    total_rows   = len(df)
    total_cols   = df.shape[1]
    attack_count = (df['Binary_Label'] == 1).sum()
    normal_count = (df['Binary_Label'] == 0).sum()
    attack_pct   = round(attack_count / total_rows * 100, 1)
    num_classes  = df['Attack Type'].nunique()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='value'>{total_rows:,}</div><div class='label'>Total Records</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div class='value'>{total_cols}</div><div class='label'>Features</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div class='value'>{attack_pct}%</div><div class='label'>Attack Traffic</div></div>", unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-card'><div class='value'>{num_classes}</div><div class='label'>Attack Classes</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>// ATTACK TYPE DISTRIBUTION</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.4, 1])

    with col1:
        counts = df['Attack Type'].value_counts()
        colors = ['#00cc66','#ff4444','#ffaa00','#cc55ff','#55aaff']
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#0d1829')
        ax.set_facecolor('#0d1829')
        bars = ax.barh(counts.index, counts.values, color=colors[:len(counts)], height=0.6)
        ax.set_xlabel('Sample Count', color='#7a9bb5')
        ax.tick_params(colors='#7a9bb5')
        ax.spines['bottom'].set_color('#1a3a5c')
        ax.spines['left'].set_color('#1a3a5c')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for bar, val in zip(bars, counts.values):
            ax.text(val + total_rows*0.005, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', color='#7a9bb5', fontsize=9)
        ax.set_title('Traffic Distribution by Attack Type', color='#00d4ff', pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        fig2.patch.set_facecolor('#0d1829')
        ax2.set_facecolor('#0d1829')
        wedges, texts, autotexts = ax2.pie(
            counts.values,
            labels=None,
            autopct='%1.1f%%',
            colors=colors[:len(counts)],
            startangle=90,
            pctdistance=0.75,
            wedgeprops=dict(width=0.6, edgecolor='#0d1829', linewidth=2)
        )
        for at in autotexts:
            at.set_color('#e0e6f0')
            at.set_fontsize(8)
        ax2.legend(counts.index, loc='lower center', bbox_to_anchor=(0.5, -0.15),
                   ncol=2, fontsize=7, labelcolor='#7a9bb5',
                   facecolor='#0d1829', edgecolor='#1a3a5c')
        ax2.set_title('Traffic Split', color='#00d4ff', pad=10)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.markdown("<div class='section-title'>// DATASET DETAILS</div>", unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Attack Types Found:**")
        badge_map = {'Normal Traffic':'badge-normal','DDoS':'badge-ddos',
                     'Port Scanning':'badge-scan','Brute Force':'badge-brute','Web Attacks':'badge-web'}
        badges = ' '.join([f"<span class='badge {badge_map.get(t,\"badge-normal\")}'>{t}</span>"
                           for t in df['Attack Type'].unique()])
        st.markdown(badges, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(df.head(5), use_container_width=True)

    with col4:
        st.markdown("**Class Count Summary:**")
        summary = df['Attack Type'].value_counts().reset_index()
        summary.columns = ['Attack Type', 'Count']
        summary['% of Total'] = (summary['Count'] / len(df) * 100).round(2).astype(str) + '%'
        st.dataframe(summary, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════
# PAGE 2 — EDA CHARTS
# ═══════════════════════════════════════════════════════
elif page == "📈 EDA Charts":

    st.markdown("""
    <div class='main-header'>
        <h1>📈 EXPLORATORY DATA ANALYSIS</h1>
        <p>Statistical analysis and visual exploration of network traffic features</p>
    </div>
    """, unsafe_allow_html=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude      = ['Binary_Label', 'Multi_Label']
    plot_cols    = [c for c in numeric_cols if c not in exclude]

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Histogram", "📦 Boxplot", "🔵 Scatter", "🔥 Heatmap"])

    # TAB 1 — Histogram
    with tab1:
        st.markdown("<div class='section-title'>// FEATURE DISTRIBUTION</div>", unsafe_allow_html=True)
        feat = st.selectbox("Select Feature", plot_cols, key='hist_feat')
        sample = df[feat].dropna().sample(min(10000, len(df)), random_state=42)
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0d1829')
        ax.set_facecolor('#0d1829')
        ax.hist(sample.clip(sample.quantile(0.01), sample.quantile(0.99)),
                bins=50, color='#00aaff', edgecolor='#0d1829', alpha=0.8)
        ax.set_title(f'Distribution of {feat}', color='#00d4ff')
        ax.set_xlabel(feat, color='#7a9bb5')
        ax.set_ylabel('Frequency', color='#7a9bb5')
        ax.tick_params(colors='#7a9bb5')
        for spine in ax.spines.values():
            spine.set_color('#1a3a5c')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean",   f"{df[feat].mean():.2f}")
        c2.metric("Median", f"{df[feat].median():.2f}")
        c3.metric("Std",    f"{df[feat].std():.2f}")
        c4.metric("Max",    f"{df[feat].max():.2f}")

    # TAB 2 — Boxplot
    with tab2:
        st.markdown("<div class='section-title'>// NORMAL vs ATTACK COMPARISON</div>", unsafe_allow_html=True)
        feat2 = st.selectbox("Select Feature", plot_cols, key='box_feat')
        normal_vals = df[df['Binary_Label']==0][feat2].dropna().sample(min(5000, len(df[df['Binary_Label']==0])), random_state=42)
        attack_vals = df[df['Binary_Label']==1][feat2].dropna().sample(min(5000, len(df[df['Binary_Label']==1])), random_state=42)
        q1, q99 = df[feat2].quantile(0.01), df[feat2].quantile(0.99)
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor('#0d1829')
        ax.set_facecolor('#0d1829')
        bp = ax.boxplot(
            [normal_vals.clip(q1, q99), attack_vals.clip(q1, q99)],
            labels=['Normal Traffic', 'Attack Traffic'],
            patch_artist=True,
            medianprops=dict(color='white', linewidth=2)
        )
        bp['boxes'][0].set_facecolor('#00cc6644')
        bp['boxes'][0].set_edgecolor('#00cc66')
        bp['boxes'][1].set_facecolor('#ff444444')
        bp['boxes'][1].set_edgecolor('#ff4444')
        ax.set_title(f'{feat2} — Normal vs Attack', color='#00d4ff')
        ax.set_ylabel(feat2, color='#7a9bb5')
        ax.tick_params(colors='#7a9bb5')
        for spine in ax.spines.values():
            spine.set_color('#1a3a5c')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # TAB 3 — Scatter
    with tab3:
        st.markdown("<div class='section-title'>// FEATURE SCATTER PLOT</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            fx = st.selectbox("X Axis", plot_cols, index=0, key='sc_x')
        with c2:
            fy = st.selectbox("Y Axis", plot_cols, index=min(1, len(plot_cols)-1), key='sc_y')

        sample_df = df.sample(min(3000, len(df)), random_state=42)
        fig, ax   = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor('#0d1829')
        ax.set_facecolor('#0d1829')
        q1x, q99x = sample_df[fx].quantile(0.01), sample_df[fx].quantile(0.99)
        q1y, q99y = sample_df[fy].quantile(0.01), sample_df[fy].quantile(0.99)
        normal = sample_df[sample_df['Binary_Label']==0]
        attack = sample_df[sample_df['Binary_Label']==1]
        ax.scatter(normal[fx].clip(q1x,q99x), normal[fy].clip(q1y,q99y),
                   alpha=0.4, color='#00cc66', s=8, label='Normal')
        ax.scatter(attack[fx].clip(q1x,q99x), attack[fy].clip(q1y,q99y),
                   alpha=0.4, color='#ff4444', s=8, label='Attack')
        ax.set_xlabel(fx, color='#7a9bb5')
        ax.set_ylabel(fy, color='#7a9bb5')
        ax.set_title(f'{fx} vs {fy}', color='#00d4ff')
        ax.tick_params(colors='#7a9bb5')
        ax.legend(facecolor='#0d1829', labelcolor='#7a9bb5', edgecolor='#1a3a5c')
        for spine in ax.spines.values():
            spine.set_color('#1a3a5c')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # TAB 4 — Heatmap
    with tab4:
        st.markdown("<div class='section-title'>// FEATURE CORRELATION HEATMAP</div>", unsafe_allow_html=True)
        top_n = st.slider("Number of features to show", 8, 20, 12)
        top_features = plot_cols[:top_n]
        corr = df[top_features].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor('#0d1829')
        ax.set_facecolor('#0d1829')
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, linewidths=0.3, linecolor='#0d1829',
                    annot_kws={'size': 7}, cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Matrix', color='#00d4ff', pad=12)
        ax.tick_params(colors='#7a9bb5', labelsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ═══════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ═══════════════════════════════════════════════════════
elif page == "🤖 Model Results":

    st.markdown("""
    <div class='main-header'>
        <h1>🤖 MODEL PERFORMANCE RESULTS</h1>
        <p>Comparison of 5 AI models trained on CICIDS-2017 network traffic data</p>
    </div>
    """, unsafe_allow_html=True)

    # Top metrics
    best_model = max(model_results, key=lambda x: model_results[x]['Accuracy'])
    best_acc   = model_results[best_model]['Accuracy']
    avg_acc    = round(sum(m['Accuracy'] for m in model_results.values()) / len(model_results), 2)
    supervised = [m for m in model_results if model_results[m]['Type'] == 'Supervised']
    best_sup_acc = max(model_results[m]['Accuracy'] for m in supervised)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='value'>{len(model_results)}</div><div class='label'>Models Trained</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div class='value'>{best_acc}%</div><div class='label'>Best Accuracy</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div class='value'>{avg_acc}%</div><div class='label'>Average Accuracy</div></div>", unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-card'><div class='value'>{best_model.split()[0]}</div><div class='label'>Best Model</div></div>", unsafe_allow_html=True)

    # Model cards
    st.markdown("<div class='section-title'>// MODEL BREAKDOWN</div>", unsafe_allow_html=True)
    for name, res in model_results.items():
        acc_bar = int(res['Accuracy'])
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(f"""
            <div class='model-card'>
                <h4>{'⭐ ' if name == best_model else ''}{name}
                    <span style='font-size:0.75rem; color:#3a5a7a; font-family:Rajdhani,sans-serif;
                    margin-left:10px; font-weight:400;'>[{res['Type']}]</span>
                </h4>
                <div style='background:#0a1220; border-radius:4px; height:8px; margin: 8px 0;'>
                    <div style='background:{res['Color']}; height:8px; border-radius:4px;
                    width:{acc_bar}%; transition: width 1s;'></div>
                </div>
                <div style='display:flex; gap:20px;'>
                    <span style='color:#7a9bb5; font-size:0.85rem;'>Accuracy: <b style='color:{res['Color']};'>{res['Accuracy']}%</b></span>
                    <span style='color:#7a9bb5; font-size:0.85rem;'>F1 Score: <b style='color:{res['Color']};'>{res['F1']}</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Comparison chart
    st.markdown("<div class='section-title'>// ACCURACY vs F1 COMPARISON</div>", unsafe_allow_html=True)
    names  = list(model_results.keys())
    accs   = [model_results[m]['Accuracy'] for m in names]
    f1s    = [model_results[m]['F1']*100   for m in names]
    colors = [model_results[m]['Color']    for m in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0d1829')

    for ax, values, title in zip(axes, [accs, f1s], ['Accuracy (%)', 'F1 Score (%)']):
        ax.set_facecolor('#0d1829')
        bars = ax.bar(names, values, color=colors, width=0.55, edgecolor='#0d1829')
        ax.set_title(title, color='#00d4ff', pad=10)
        ax.set_ylim([0, 110])
        ax.set_ylabel('Score', color='#7a9bb5')
        ax.tick_params(colors='#7a9bb5', axis='y')
        ax.tick_params(colors='#e0e6f0', axis='x', rotation=20)
        for spine in ax.spines.values():
            spine.set_color('#1a3a5c')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}', ha='center', va='bottom', color='#e0e6f0', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Explanation table
    st.markdown("<div class='section-title'>// MODEL EXPLANATION</div>", unsafe_allow_html=True)
    explanation = {
        'Random Forest':    'Baseline supervised model. 100 decision trees voting together.',
        'LightGBM':         'Fast gradient boosting. Best supervised model. SHAP explainability.',
        'Isolation Forest': 'Unsupervised anomaly detector. No labels needed. Lower accuracy expected.',
        'TabNet':           'Deep learning for tabular data by Google. Uses attention mechanism.',
        'Autoencoder':      'Trains on normal traffic only. High error = attack detected.',
    }
    for name, exp in explanation.items():
        acc = model_results[name]['Accuracy']
        color = model_results[name]['Color']
        st.markdown(f"""
        <div style='display:flex; align-items:center; gap:12px; padding:8px 0;
        border-bottom:1px solid #1a3a5c;'>
            <div style='width:120px; color:{color}; font-family:Share Tech Mono,monospace;
            font-size:0.8rem;'>{name}</div>
            <div style='width:70px; color:{color}; font-size:0.85rem;'>{acc}%</div>
            <div style='color:#7a9bb5; font-size:0.85rem;'>{exp}</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# PAGE 4 — LIVE PREDICTION
# ═══════════════════════════════════════════════════════
elif page == "🔍 Live Prediction":

    st.markdown("""
    <div class='main-header'>
        <h1>🔍 LIVE THREAT PREDICTION</h1>
        <p>Enter network traffic values and get an instant AI prediction</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#0d1829; border:1px solid #1a3a5c; border-radius:8px;
    padding:14px 18px; margin-bottom:20px; color:#7a9bb5; font-size:0.9rem;'>
    ℹ️ This demo uses a rule-based prediction engine based on patterns learned from CICIDS-2017.
    In production, the saved LightGBM model would be loaded here for real predictions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-title'>// INPUT NETWORK TRAFFIC FEATURES</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        flow_duration    = st.number_input("Flow Duration (μs)",       min_value=0, max_value=5000000, value=100000, step=1000)
        fwd_packets      = st.number_input("Total Fwd Packets",         min_value=0, max_value=10000,   value=10)
        bwd_packets      = st.number_input("Total Bwd Packets",         min_value=0, max_value=10000,   value=8)

    with col2:
        fwd_pkt_len_mean = st.number_input("Fwd Packet Length Mean",   min_value=0.0, max_value=10000.0, value=80.0)
        bwd_pkt_len_mean = st.number_input("Bwd Packet Length Mean",   min_value=0.0, max_value=10000.0, value=120.0)
        flow_bytes_s     = st.number_input("Flow Bytes/s",             min_value=0.0, max_value=1e8,     value=5000.0)

    with col3:
        flow_pkts_s      = st.number_input("Flow Packets/s",           min_value=0.0, max_value=100000.0, value=50.0)
        syn_flag         = st.number_input("SYN Flag Count",            min_value=0,   max_value=1000,     value=1)
        psh_flag         = st.number_input("PSH Flag Count",            min_value=0,   max_value=1000,     value=0)

    st.markdown("<br>", unsafe_allow_html=True)

    # Preset traffic scenarios
    st.markdown("<div class='section-title'>// OR LOAD A PRESET SCENARIO</div>", unsafe_allow_html=True)
    preset = st.selectbox("Choose Scenario", [
        "Custom (manual input above)",
        "Normal Web Browsing",
        "DDoS Attack Pattern",
        "Port Scan Pattern",
        "Brute Force Pattern",
        "Web Attack Pattern"
    ])

    preset_values = {
        "Normal Web Browsing":  [150000, 12, 10, 85,  120, 4000,  30,  1, 1],
        "DDoS Attack Pattern":  [500,    500,0, 40,   0,   8000000,50000,100,0],
        "Port Scan Pattern":    [160,    1,  0, 0,    0,   0,     6000, 1, 0],
        "Brute Force Pattern":  [1000,   2,  2, 50,   50,  50000, 1000, 2, 0],
        "Web Attack Pattern":   [80000,  5,  3, 400,  200, 20000, 80,   1, 1],
    }

    if preset != "Custom (manual input above)" and preset in preset_values:
        v = preset_values[preset]
        flow_duration=v[0]; fwd_packets=v[1]; bwd_packets=v[2]
        fwd_pkt_len_mean=v[3]; bwd_pkt_len_mean=v[4]; flow_bytes_s=v[5]
        flow_pkts_s=v[6]; syn_flag=v[7]; psh_flag=v[8]
        st.info(f"Loaded preset: **{preset}**")

    # Predict button
    if st.button("🔍  ANALYZE TRAFFIC", use_container_width=True):

        # Simple rule-based prediction engine
        # (In production: load your saved LightGBM model)
        score = 0
        attack_type = "Normal Traffic"

        # DDoS — high packet rate, very short duration
        if flow_pkts_s > 10000 or (fwd_packets > 200 and flow_duration < 5000):
            attack_type = "DDoS"
            score = 95

        # Port Scan — very few packets, tiny duration
        elif flow_duration < 500 and fwd_packets <= 1 and fwd_pkt_len_mean < 10:
            attack_type = "Port Scanning"
            score = 88

        # Brute Force — high packet rate, small packets
        elif flow_pkts_s > 500 and fwd_pkt_len_mean < 100 and syn_flag > 1:
            attack_type = "Brute Force"
            score = 82

        # Web Attack — medium flow, large forward packets
        elif fwd_pkt_len_mean > 300 and flow_bytes_s > 10000 and bwd_packets < 5:
            attack_type = "Web Attacks"
            score = 78

        # Normal
        else:
            attack_type = "Normal Traffic"
            score = 94

        is_attack = attack_type != "Normal Traffic"
        confidence = score

        # Display result
        st.markdown("<br>", unsafe_allow_html=True)
        if is_attack:
            st.markdown(f"""
            <div class='result-attack'>
                <h2>⚠️ THREAT DETECTED</h2>
                <div style='font-size:1.5rem; color:#ffaaaa; margin:8px 0;'>{attack_type}</div>
                <div style='color:#cc4444; font-size:0.9rem;'>Confidence: {confidence}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-normal'>
                <h2>✅ NORMAL TRAFFIC</h2>
                <div style='font-size:1.5rem; color:#aaffcc; margin:8px 0;'>No Threat Detected</div>
                <div style='color:#44cc88; font-size:0.9rem;'>Confidence: {confidence}%</div>
            </div>
            """, unsafe_allow_html=True)

        # Feature summary
        st.markdown("<br><div class='section-title'>// INPUT SUMMARY</div>", unsafe_allow_html=True)
        input_df = pd.DataFrame({
            'Feature': ['Flow Duration','Fwd Packets','Bwd Packets',
                        'Fwd Pkt Len Mean','Bwd Pkt Len Mean',
                        'Flow Bytes/s','Flow Pkts/s','SYN Flags','PSH Flags'],
            'Value': [flow_duration, fwd_packets, bwd_packets,
                      fwd_pkt_len_mean, bwd_pkt_len_mean,
                      flow_bytes_s, flow_pkts_s, syn_flag, psh_flag]
        })
        st.dataframe(input_df, use_container_width=True, hide_index=True)
