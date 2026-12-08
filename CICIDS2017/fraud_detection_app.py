"""
🛡️ Fraud Detection & Anomaly Monitoring — Streamlit Dashboard
Part 4: Fundamentals of Data Science
Run: streamlit run fraud_detection_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score,
    precision_recall_curve, average_precision_score
)
from sklearn.utils import resample

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0d1117; }

    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #141824 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    }
    .metric-card .value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #63b3ed;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    .fraud-badge {
        background: #c53030;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .normal-badge {
        background: #276749;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        border-left: 4px solid #63b3ed;
        padding-left: 12px;
        margin: 24px 0 16px 0;
    }
    .alert-box {
        background: #2d1515;
        border: 1px solid #e53e3e;
        border-radius: 8px;
        padding: 14px;
        margin: 8px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #fc8181;
    }
    .info-box {
        background: #1a2744;
        border: 1px solid #3182ce;
        border-radius: 8px;
        padding: 14px;
        margin: 8px 0;
        color: #90cdf4;
        font-size: 0.85rem;
    }
    div[data-testid="stSidebar"] {
        background: #0f1520;
        border-right: 1px solid #2d3748;
    }
    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #a0aec0 !important;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA GENERATION (Cached)
# ─────────────────────────────────────────────
@st.cache_data
def generate_data(n_normal=9000, n_fraud=300, seed=42):
    np.random.seed(seed)

    nf = np.random.randn(n_normal, 28)
    na = np.abs(np.random.exponential(80,   n_normal))
    nt = np.sort(np.random.uniform(0, 172800, n_normal))

    ff = np.random.randn(n_fraud, 28)
    ff[:, 0]  -= 4.0
    ff[:, 3]  += 3.5
    ff[:, 9]  -= 3.0
    ff[:, 11] += 4.0
    fa = np.abs(np.random.exponential(200, n_fraud)) + 50
    ft = np.random.uniform(0, 172800, n_fraud)

    features = np.vstack([nf, ff])
    amounts  = np.concatenate([na, fa])
    times    = np.concatenate([nt, ft])
    labels   = np.concatenate([np.zeros(n_normal), np.ones(n_fraud)])

    cols = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Time', 'Class']
    df   = pd.DataFrame(np.column_stack([features, amounts, times, labels]), columns=cols)
    df['Class'] = df['Class'].astype(int)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@st.cache_resource
def train_models(df_hash):
    df = st.session_state.df.copy()

    scaler = StandardScaler()
    df['Amount_sc'] = scaler.fit_transform(df[['Amount']])
    df['Time_sc']   = scaler.fit_transform(df[['Time']])

    feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_sc', 'Time_sc']
    X = df[feature_cols].values
    y = df['Class'].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Balance
    tr_df = pd.DataFrame(X_tr, columns=feature_cols)
    tr_df['Class'] = y_tr
    maj  = tr_df[tr_df.Class == 0]
    minn = tr_df[tr_df.Class == 1]
    minn_up = resample(minn, replace=True, n_samples=len(maj)//2, random_state=42)
    tr_bal = pd.concat([maj, minn_up]).sample(frac=1, random_state=42)
    X_tr_b = tr_bal[feature_cols].values
    y_tr_b = tr_bal['Class'].values

    iso = IsolationForest(n_estimators=150, contamination=0.03, random_state=42, n_jobs=-1)
    iso.fit(X_tr)

    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr.fit(X_tr_b, y_tr_b)

    rf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced',
                                random_state=42, n_jobs=-1)
    rf.fit(X_tr_b, y_tr_b)

    return iso, lr, rf, X_te, y_te, feature_cols, scaler


# ─────────────────────────────────────────────
# RULE-BASED AGENT
# ─────────────────────────────────────────────
def rule_predict(df, amount_thresh, v1_thresh, v4_thresh):
    flags = (
        (df['Amount'] > amount_thresh).astype(int) +
        (df['V1'] < v1_thresh).astype(int) +
        (df['V4'] > v4_thresh).astype(int)
    )
    return (flags >= 2).astype(int)


# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
def main():
    # ── Header ──
    st.markdown("""
    <div style='background: linear-gradient(90deg, #1a1f2e 0%, #0d1117 100%);
                border-bottom: 1px solid #2d3748; padding: 24px 32px; margin-bottom: 24px;'>
        <h1 style='color:#e2e8f0; margin:0; font-size:2rem;'>🛡️ Fraud Detection & Anomaly Monitoring</h1>
        <p style='color:#718096; margin:6px 0 0 0; font-size:0.95rem;'>
            Intelligent Agent Dashboard — Part 4: Fundamentals of Data Science
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### ⚙️ Dataset Controls")
        n_normal = st.slider("Normal Transactions", 3000, 15000, 9000, 1000)
        n_fraud  = st.slider("Fraud Transactions",  100,  800,   300,  50)
        seed     = st.number_input("Random Seed", value=42, step=1)

        st.markdown("---")
        st.markdown("### 🔎 Rule-Based Agent Thresholds")
        amount_thresh = st.slider("Amount Threshold ($)", 100, 1000, 400, 50)
        v1_thresh     = st.slider("V1 Threshold (below)", -5.0, -0.5, -2.5, 0.1)
        v4_thresh     = st.slider("V4 Threshold (above)",  0.5,  5.0,  2.5, 0.1)

        st.markdown("---")
        st.markdown("### 🤖 ML Agent Threshold")
        ml_thresh = st.slider("ML Fraud Score Threshold", 0.1, 0.9, 0.45, 0.05)

        generate_btn = st.button("🔄 Regenerate & Retrain", use_container_width=True)

    # ── Load Data ──
    if 'df' not in st.session_state or generate_btn:
        with st.spinner("Generating dataset and training models..."):
            st.session_state.df = generate_data(n_normal, n_fraud, int(seed))
            st.session_state.df_hash = f"{n_normal}_{n_fraud}_{seed}"

    df = st.session_state.df

    with st.spinner("Training ML models..."):
        iso, lr, rf, X_te, y_te, feat_cols, scaler = train_models(st.session_state.df_hash)

    # ── Tabs ──
    tabs = st.tabs([
        "📊 Dataset Overview",
        "🔍 EDA",
        "📈 Model Performance",
        "🤖 Live Agent Tester",
        "🏆 Model Comparison"
    ])

    # ═══════════════════════════════════════
    # TAB 1 — DATASET OVERVIEW
    # ═══════════════════════════════════════
    with tabs[0]:
        st.markdown('<div class="section-header">Dataset Statistics</div>', unsafe_allow_html=True)

        fraud_count  = (df.Class == 1).sum()
        normal_count = (df.Class == 0).sum()
        fraud_pct    = df.Class.mean() * 100

        c1, c2, c3, c4 = st.columns(4)
        for col, val, lbl in zip(
            [c1, c2, c3, c4],
            [f"{len(df):,}", f"{normal_count:,}", f"{fraud_count:,}", f"{fraud_pct:.2f}%"],
            ["Total Transactions", "Normal", "Fraudulent", "Fraud Rate"]
        ):
            col.markdown(f"""
            <div class="metric-card">
                <div class="value">{val}</div>
                <div class="label">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Sample Transactions</div>', unsafe_allow_html=True)
        preview_cols = ['V1', 'V4', 'V10', 'V12', 'Amount', 'Time', 'Class']
        sample       = df[preview_cols].head(10).copy()
        sample['Class'] = sample['Class'].map({0: '✅ Normal', 1: '🚨 FRAUD'})
        st.dataframe(sample, use_container_width=True)

        st.markdown('<div class="section-header">Class Distribution</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor='#0d1117')
        for ax in axes: ax.set_facecolor('#1a1f2e')

        axes[0].bar(['Normal', 'Fraud'], [normal_count, fraud_count],
                    color=['#48bb78', '#fc8181'], edgecolor='#0d1117', linewidth=1.5)
        axes[0].set_title('Transaction Count', color='#e2e8f0', fontweight='bold')
        axes[0].tick_params(colors='#718096')
        for spine in axes[0].spines.values(): spine.set_edgecolor('#2d3748')
        for i, v in enumerate([normal_count, fraud_count]):
            axes[0].text(i, v + 30, f'{v:,}', ha='center', color='#e2e8f0', fontweight='bold')

        axes[1].pie([normal_count, fraud_count], labels=['Normal', 'Fraud'],
                    autopct='%1.2f%%', colors=['#48bb78', '#fc8181'],
                    startangle=90, textprops={'color': '#e2e8f0', 'fontsize': 12},
                    wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2})
        axes[1].set_title('Proportion', color='#e2e8f0', fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ═══════════════════════════════════════
    # TAB 2 — EDA
    # ═══════════════════════════════════════
    with tabs[1]:
        st.markdown('<div class="section-header">Feature Distributions: Normal vs Fraud</div>',
                    unsafe_allow_html=True)

        key_feats = ['V1', 'V4', 'V10', 'V12']
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor='#0d1117')
        for ax, feat in zip(axes.flatten(), key_feats):
            ax.set_facecolor('#1a1f2e')
            n_data = df[df.Class == 0][feat]
            f_data = df[df.Class == 1][feat]
            ax.hist(n_data, bins=50, alpha=0.6, color='#48bb78', label='Normal', density=True)
            ax.hist(f_data, bins=50, alpha=0.7, color='#fc8181', label='Fraud',  density=True)
            ax.set_title(f'Distribution of {feat}', color='#e2e8f0', fontweight='bold')
            ax.tick_params(colors='#718096')
            for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
            ax.legend(facecolor='#1a1f2e', labelcolor='#e2e8f0')

        plt.suptitle('Key Feature Distributions', color='#e2e8f0', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown('<div class="section-header">Transaction Amount Analysis</div>',
                    unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor='#0d1117')
        for ax, cls, clr, lbl in zip(axes, [0, 1], ['#48bb78', '#fc8181'], ['Normal', 'Fraud']):
            ax.set_facecolor('#1a1f2e')
            data = df[df.Class == cls]['Amount']
            ax.hist(data, bins=60, color=clr, alpha=0.85, edgecolor='#0d1117')
            ax.axvline(data.mean(), color='#ffd700', linestyle='--', linewidth=2,
                       label=f'Mean: ${data.mean():.1f}')
            ax.set_title(f'{lbl} — Amount Distribution', color='#e2e8f0', fontweight='bold')
            ax.set_xlabel('Amount ($)', color='#718096')
            ax.tick_params(colors='#718096')
            for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
            ax.legend(facecolor='#1a1f2e', labelcolor='#e2e8f0')

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        top_cols = ['V1', 'V4', 'V10', 'V12', 'V14', 'V17', 'Amount', 'Class']
        corr     = df[top_cols].corr()
        fig, ax  = plt.subplots(figsize=(9, 7), facecolor='#0d1117')
        ax.set_facecolor('#1a1f2e')
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=0.5, ax=ax,
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation — Key Features vs Class', color='#e2e8f0',
                     fontweight='bold', fontsize=13, pad=15)
        plt.setp(ax.get_xticklabels(), color='#a0aec0')
        plt.setp(ax.get_yticklabels(), color='#a0aec0')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ═══════════════════════════════════════
    # TAB 3 — MODEL PERFORMANCE
    # ═══════════════════════════════════════
    with tabs[2]:
        # Predictions
        iso_raw   = iso.predict(X_te)
        iso_pred  = (iso_raw == -1).astype(int)
        iso_score = -iso.decision_function(X_te)

        lr_pred  = lr.predict(X_te)
        lr_score = lr.predict_proba(X_te)[:, 1]

        rf_pred  = rf.predict(X_te)
        rf_score = rf.predict_proba(X_te)[:, 1]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-header">Confusion Matrices</div>',
                        unsafe_allow_html=True)
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor='#0d1117')
            for ax, (name, preds) in zip(axes, [
                ('Isolation Forest', iso_pred),
                ('Logistic Reg.', lr_pred),
                ('Random Forest', rf_pred)
            ]):
                ax.set_facecolor('#1a1f2e')
                cm = confusion_matrix(y_te, preds)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                            xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'],
                            linewidths=1, cbar=False)
                ax.set_title(f'{name}\nF1={f1_score(y_te, preds):.3f}',
                             color='#e2e8f0', fontsize=10, fontweight='bold')
                ax.set_xlabel('Predicted', color='#718096', fontsize=9)
                ax.set_ylabel('Actual',    color='#718096', fontsize=9)
                plt.setp(ax.get_xticklabels(), color='#a0aec0', fontsize=8)
                plt.setp(ax.get_yticklabels(), color='#a0aec0', fontsize=8)

            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col2:
            st.markdown('<div class="section-header">ROC Curves</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 4.5), facecolor='#0d1117')
            ax.set_facecolor('#1a1f2e')
            for name, scores, clr in [
                ('Isolation Forest', iso_score, '#f6c90e'),
                ('Logistic Reg.',    lr_score,  '#63b3ed'),
                ('Random Forest',    rf_score,  '#68d391'),
            ]:
                fpr, tpr, _ = roc_curve(y_te, scores)
                auc_val     = roc_auc_score(y_te, scores)
                ax.plot(fpr, tpr, color=clr, lw=2, label=f'{name} (AUC={auc_val:.3f})')
            ax.plot([0,1],[0,1],'--', color='#4a5568', lw=1)
            ax.set_xlabel('False Positive Rate', color='#718096')
            ax.set_ylabel('True Positive Rate',  color='#718096')
            ax.set_title('ROC Curves', color='#e2e8f0', fontweight='bold')
            ax.tick_params(colors='#718096')
            for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
            ax.legend(facecolor='#1a1f2e', labelcolor='#e2e8f0', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.markdown('<div class="section-header">Feature Importances — Random Forest</div>',
                    unsafe_allow_html=True)
        importances = pd.Series(rf.feature_importances_, index=feat_cols).nlargest(15).sort_values()
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0d1117')
        ax.set_facecolor('#1a1f2e')
        colors_fi = ['#fc8181' if v > importances.quantile(0.7) else '#63b3ed' for v in importances]
        importances.plot(kind='barh', color=colors_fi, edgecolor='#0d1117', ax=ax)
        ax.set_title('Top 15 Feature Importances', color='#e2e8f0', fontweight='bold', fontsize=13)
        ax.set_xlabel('Importance Score', color='#718096')
        ax.tick_params(colors='#a0aec0')
        for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
        leg_patches = [
            mpatches.Patch(color='#fc8181', label='High importance'),
            mpatches.Patch(color='#63b3ed', label='Medium importance'),
        ]
        ax.legend(handles=leg_patches, facecolor='#1a1f2e', labelcolor='#e2e8f0')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ═══════════════════════════════════════
    # TAB 4 — LIVE AGENT TESTER
    # ═══════════════════════════════════════
    with tabs[3]:
        st.markdown('<div class="section-header">🔴 Live Transaction Inspector</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            Simulate a transaction and run it through both the Rule-Based Agent and the
            ML-powered Random Forest Agent in real time.
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b, col_c = st.columns(3)
        t_amount = col_a.number_input("Transaction Amount ($)", 0.0, 5000.0, 150.0, 10.0)
        t_v1     = col_b.number_input("V1 Feature", -10.0, 10.0, 0.0, 0.1)
        t_v4     = col_c.number_input("V4 Feature", -10.0, 10.0, 0.0, 0.1)

        col_d, col_e, col_f = st.columns(3)
        t_v10 = col_d.number_input("V10 Feature", -10.0, 10.0, 0.0, 0.1)
        t_v12 = col_e.number_input("V12 Feature", -10.0, 10.0, 0.0, 0.1)
        t_v14 = col_f.number_input("V14 Feature", -10.0, 10.0, 0.0, 0.1)

        presets_col, _ = st.columns([2, 3])
        with presets_col:
            preset = st.selectbox("Quick Presets", [
                "Manual Entry",
                "🟢 Normal Transaction",
                "🔴 Obvious Fraud",
                "🟡 Borderline Case"
            ])

        if preset == "🟢 Normal Transaction":
            t_amount, t_v1, t_v4, t_v10, t_v12, t_v14 = 45.0, 0.5, 0.3, -0.2, 0.1, 0.4
        elif preset == "🔴 Obvious Fraud":
            t_amount, t_v1, t_v4, t_v10, t_v12, t_v14 = 780.0, -4.5, 4.2, -3.8, 5.0, -3.5
        elif preset == "🟡 Borderline Case":
            t_amount, t_v1, t_v4, t_v10, t_v12, t_v14 = 420.0, -2.7, 2.8, -1.5, 2.0, -1.2

        if st.button("🚀 Inspect Transaction", use_container_width=True):
            # Rule-based check
            rule_flags = []
            if t_amount > amount_thresh: rule_flags.append(f"⚠️ High amount: ${t_amount:.2f}")
            if t_v1 < v1_thresh:         rule_flags.append(f"⚠️ V1 anomaly: {t_v1:.2f}")
            if t_v4 > v4_thresh:         rule_flags.append(f"⚠️ V4 anomaly: {t_v4:.2f}")
            rule_fraud = len(rule_flags) >= 2

            # ML check (build feature vector)
            row_dict = {f'V{i}': 0.0 for i in range(1, 29)}
            row_dict.update({'V1': t_v1, 'V4': t_v4, 'V10': t_v10,
                             'V12': t_v12, 'V14': t_v14,
                             'Amount': t_amount, 'Time': 86400.0})
            row_df = pd.DataFrame([row_dict])
            tmp_scaler = StandardScaler()
            row_df['Amount_sc'] = (t_amount - 80) / 100
            row_df['Time_sc']   = 0.0
            X_live   = row_df[feat_cols].values
            ml_score = rf.predict_proba(X_live)[0, 1]
            ml_fraud = ml_score >= ml_thresh

            # Hybrid decision
            hybrid_fraud = rule_fraud or ml_fraud

            st.markdown("---")
            r1, r2, r3 = st.columns(3)

            def verdict_html(is_fraud, label):
                if is_fraud:
                    return f"<div class='metric-card'><div class='value' style='color:#fc8181'>🚨 FRAUD</div><div class='label'>{label}</div></div>"
                return f"<div class='metric-card'><div class='value' style='color:#68d391'>✅ NORMAL</div><div class='label'>{label}</div></div>"

            r1.markdown(verdict_html(rule_fraud, "Rule-Based Agent"), unsafe_allow_html=True)
            r2.markdown(verdict_html(ml_fraud,   f"ML Agent (score: {ml_score:.3f})"), unsafe_allow_html=True)
            r3.markdown(verdict_html(hybrid_fraud, "Hybrid Agent Decision"), unsafe_allow_html=True)

            if rule_flags:
                st.markdown("**Rule Flags Triggered:**")
                for flag in rule_flags:
                    st.markdown(f'<div class="alert-box">{flag}</div>', unsafe_allow_html=True)
            else:
                st.markdown("""<div class="info-box">✅ No rule flags triggered for this transaction.</div>""",
                            unsafe_allow_html=True)

            # Score gauge
            fig, ax = plt.subplots(figsize=(7, 2.5), facecolor='#0d1117')
            ax.set_facecolor('#1a1f2e')
            gradient = np.linspace(0, 1, 300).reshape(1, -1)
            ax.imshow(gradient, aspect='auto', cmap='RdYlGn_r',
                      extent=[0, 1, 0, 1], vmin=0, vmax=1)
            ax.axvline(ml_score, color='white', lw=3, label=f'Score: {ml_score:.3f}')
            ax.axvline(ml_thresh, color='#ffd700', lw=2, linestyle='--',
                       label=f'Threshold: {ml_thresh:.2f}')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel('Fraud Probability Score', color='#a0aec0')
            ax.set_title('ML Fraud Score Gauge', color='#e2e8f0', fontweight='bold')
            ax.tick_params(colors='#a0aec0')
            for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
            ax.legend(facecolor='#1a1f2e', labelcolor='#e2e8f0')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    # ═══════════════════════════════════════
    # TAB 5 — MODEL COMPARISON
    # ═══════════════════════════════════════
    with tabs[4]:
        st.markdown('<div class="section-header">📊 All Models — Head to Head</div>',
                    unsafe_allow_html=True)

        iso_raw   = iso.predict(X_te)
        iso_pred  = (iso_raw == -1).astype(int)
        iso_score = -iso.decision_function(X_te)
        lr_pred   = lr.predict(X_te)
        lr_score  = lr.predict_proba(X_te)[:, 1]
        rf_pred   = rf.predict(X_te)
        rf_score  = rf.predict_proba(X_te)[:, 1]

        te_df = df.sample(len(X_te), random_state=99).reset_index(drop=True)
        rule_preds_te = rule_predict(te_df, amount_thresh, v1_thresh, v4_thresh).values

        results = []
        for name, preds, scores in [
            ('Rule-Based Agent',    rule_preds_te, rule_preds_te.astype(float)),
            ('Isolation Forest',   iso_pred,       iso_score),
            ('Logistic Regression',lr_pred,        lr_score),
            ('Random Forest',      rf_pred,        rf_score),
        ]:
            results.append({
                'Model'    : name,
                'Precision': round(precision_score(y_te, preds, zero_division=0), 4),
                'Recall'   : round(recall_score(y_te, preds, zero_division=0), 4),
                'F1-Score' : round(f1_score(y_te, preds, zero_division=0), 4),
                'ROC-AUC'  : round(roc_auc_score(y_te, scores), 4),
            })

        result_df = pd.DataFrame(results)
        st.dataframe(
            result_df.style
            .highlight_max(subset=['Precision','Recall','F1-Score','ROC-AUC'],
                           color='#1a4731', props='color: #68d391; font-weight: bold')
            .set_properties(**{'background-color': '#1a1f2e', 'color': '#e2e8f0'}),
            use_container_width=True, hide_index=True
        )

        # Bar chart comparison
        fig, axes = plt.subplots(1, 4, figsize=(14, 5), facecolor='#0d1117')
        metrics  = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        colors_m = ['#63b3ed', '#68d391', '#fbd38d', '#fc8181']

        for ax, metric, clr in zip(axes, metrics, colors_m):
            ax.set_facecolor('#1a1f2e')
            vals  = result_df[metric].values
            names = [n.replace(' ', '\n') for n in result_df['Model'].values]
            bars  = ax.bar(names, vals, color=clr, alpha=0.85, edgecolor='#0d1117', linewidth=1.5)
            ax.set_title(metric, color='#e2e8f0', fontweight='bold')
            ax.set_ylim(0, 1.15)
            ax.tick_params(colors='#718096', labelsize=8)
            for spine in ax.spines.values(): spine.set_edgecolor('#2d3748')
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{val:.3f}', ha='center', va='bottom',
                        color='#e2e8f0', fontsize=8, fontweight='bold')

        plt.suptitle('Model Comparison — All Metrics', color='#e2e8f0',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("""
        <div class="info-box" style="margin-top:16px;">
            <strong>💡 Key Insight:</strong> In fraud detection, <em>Recall</em> (catching all fraud)
            is typically more important than Precision. Missing a fraud case is costlier
            than a false alarm. Use the ML Threshold slider to tune this trade-off.
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
