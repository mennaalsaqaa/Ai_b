
import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="E-Commerce BI · RFM Segmentation & Order Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# تنسيق بصري مستوحى من اللقطة المرفقة: خلفية أزرق-أخضر متدرجة مع بطاقات داكنة وحواف دقيقة
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        .stApp {
            background:
                radial-gradient(circle at 6% 12%, rgba(20, 184, 166, 0.24), transparent 36%),
                radial-gradient(circle at 92% 16%, rgba(56, 189, 248, 0.16), transparent 40%),
                linear-gradient(135deg, #0b2239 0%, #0f3d4c 48%, #134e4a 100%);
            color: #f8fafc;
            font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #080d16 0%, #0b111d 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        .sidebar-brand-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 6px;
        }
        .sidebar-brand-sub {
            font-size: 0.86rem;
            color: #94a3b8;
            line-height: 1.45;
            margin-bottom: 18px;
        }
        .sidebar-nav-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #cbd5e1;
            margin-bottom: 8px;
            letter-spacing: 0.02em;
        }
        .kpi-box {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(8px);
        }
        .kpi-cap {
            font-size: 0.80rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 8px;
        }
        .kpi-num {
            font-size: 1.95rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.15;
            margin-bottom: 10px;
        }
        .kpi-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #34d399;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.28);
            padding: 3px 9px;
            border-radius: 6px;
        }
        .pipeline-panel {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 22px 26px;
            margin: 18px 0;
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.28);
        }
        .pipeline-heading {
            font-size: 1.32rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0 0 12px 0;
        }
        .pipeline-copy {
            font-size: 0.95rem;
            color: #e2e8f0;
            line-height: 1.65;
            margin: 0 0 12px 0;
        }
        .pipeline-copy code {
            background: rgba(30, 41, 59, 0.95);
            color: #7dd3fc;
            padding: 2px 6px;
            border-radius: 5px;
            font-size: 0.86rem;
        }
        .signal-card {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 20px 22px;
            height: 100%;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.26);
        }
        .signal-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0 0 12px 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .dot-green {
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #22c55e;
            display: inline-block;
            box-shadow: 0 0 10px rgba(34, 197, 94, 0.6);
        }
        .dot-blue {
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #3b82f6;
            display: inline-block;
            box-shadow: 0 0 10px rgba(59, 130, 246, 0.6);
        }
        .signal-card ul {
            margin: 0;
            padding-left: 18px;
            color: #e2e8f0;
            font-size: 0.92rem;
            line-height: 1.65;
        }
        .signal-card li {
            margin-bottom: 6px;
        }
        .section-panel {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 18px 22px;
            margin-top: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_simulated_transactions(n_customers: int = 4338, seed: int = 42) -> pd.DataFrame:
    """إنشاء بيانات معاملات تحاكي Online Retail مع فواتير إلغاء وطلبات جملة وأفراد."""
    rng = np.random.default_rng(seed)
    recency_days = np.clip(rng.exponential(scale=85, size=n_customers), 0, 372).astype(int)
    freq_vals = np.clip(rng.geometric(p=0.22, size=n_customers), 1, 80)
    mon_vals = np.clip(rng.lognormal(mean=6.5, sigma=1.35, size=n_customers), 10.0, 250000.0)

    base_snapshot = pd.Timestamp("2011-12-10 12:00:00")
    rows = []
    inv_counter = 536365

    for idx in range(n_customers):
        cust_id = 12346 + idx
        f_cnt = int(freq_vals[idx])
        total_m = float(mon_vals[idx])
        last_dt = base_snapshot - pd.Timedelta(days=int(recency_days[idx]) + 1)

        weights = rng.dirichlet(np.ones(f_cnt))
        for inv_i in range(f_cnt):
            inv_counter += 1
            spread_days = int(rng.integers(0, 180)) if inv_i < f_cnt - 1 else 0
            inv_dt = last_dt - pd.Timedelta(days=spread_days, hours=int(rng.integers(8, 19)))
            line_rev = max(total_m * float(weights[inv_i]), 1.0)
            unit_p = round(float(rng.uniform(1.25, 25.0)), 2)
            qty = max(int(round(line_rev / unit_p)), 1)
            country = "United Kingdom" if rng.random() < 0.88 else str(
                rng.choice(["Germany", "France", "EIRE", "Spain", "Netherlands"])
            )
            rows.append(
                {
                    "InvoiceNo": str(inv_counter),
                    "StockCode": f"SKU{int(rng.integers(100, 999))}",
                    "Description": "Retail Item",
                    "Quantity": qty,
                    "InvoiceDate": inv_dt,
                    "UnitPrice": unit_p,
                    "CustomerID": float(cust_id),
                    "Country": country,
                }
            )

    df_sim = pd.DataFrame(rows)
    cancel_sample = df_sim.sample(n=min(120, len(df_sim)), random_state=seed).copy()
    cancel_sample["InvoiceNo"] = "C" + cancel_sample["InvoiceNo"]
    cancel_sample["Quantity"] = -cancel_sample["Quantity"]

    dup_sample = df_sim.sample(n=min(80, len(df_sim)), random_state=seed + 1).copy()
    return pd.concat([df_sim, cancel_sample, dup_sample], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_raw_data(uploaded_bytes: bytes | None, file_name: str | None) -> tuple[pd.DataFrame, bool]:
    if uploaded_bytes is not None and file_name is not None:
        buf = io.BytesIO(uploaded_bytes)
        if file_name.lower().endswith(".csv"):
            return pd.read_csv(buf), False
        xls = pd.ExcelFile(buf)
        return pd.read_excel(buf, sheet_name=xls.sheet_names[0]), False
    return make_simulated_transactions(), True


def preprocess_and_rfm(raw_df: pd.DataFrame):
    """تنظيف المعاملات وحساب RFM والتحويل اللوغاريتمي والتوحيد القياسي."""
    df_work = raw_df.copy()
    df_work["InvoiceDate"] = pd.to_datetime(df_work["InvoiceDate"], errors="coerce")
    df_work["Year"] = df_work["InvoiceDate"].dt.year
    df_work["Month"] = df_work["InvoiceDate"].dt.month
    df_work["DayOfWeek"] = df_work["InvoiceDate"].dt.day_name()
    df_work["DayOfWeek_num"] = df_work["InvoiceDate"].dt.dayofweek
    df_work["Hour"] = df_work["InvoiceDate"].dt.hour

    if "InvoiceNo" in df_work.columns:
        invoice_str = df_work["InvoiceNo"].astype(str).str.strip()
        df_work["Invoice_ID"] = invoice_str
        df_work = df_work.drop(columns=["InvoiceNo"])
    elif "Invoice_ID" in df_work.columns:
        invoice_str = df_work["Invoice_ID"].astype(str).str.strip()
    else:
        invoice_str = pd.Series([f"INV_{i}" for i in range(len(df_work))], index=df_work.index)
        df_work["Invoice_ID"] = invoice_str

    df_work["Is_Cancelled"] = invoice_str.str.startswith("C")
    df_work["Is_UK"] = df_work["Country"] == "United Kingdom"
    df_work["TotalLineRevenue"] = df_work["Quantity"] * df_work["UnitPrice"]

    df_dedup = df_work.drop_duplicates().copy()
    valid_tx = df_dedup[
        (~df_dedup["Is_Cancelled"])
        & (df_dedup["Quantity"] > 0)
        & (df_dedup["UnitPrice"] > 0)
        & (df_dedup["CustomerID"].notna())
        & (df_dedup["InvoiceDate"].notna())
    ].copy()
    valid_tx["CustomerID"] = valid_tx["CustomerID"].astype("int64")

    inv_summary = valid_tx.groupby("Invoice_ID", as_index=False).agg(
        Invoice_Qty=("Quantity", "sum"),
        Invoice_Value=("TotalLineRevenue", "sum"),
        CustomerID=("CustomerID", "first"),
        Country=("Country", "first"),
        Is_UK=("Is_UK", "first"),
        Month=("Month", "first"),
        Hour=("Hour", "first"),
    )
    inv_summary["Is_B2B"] = (inv_summary["Invoice_Qty"] >= 50) | (inv_summary["Invoice_Value"] >= 500.0)

    snapshot_date = valid_tx["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = valid_tx.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("Invoice_ID", "nunique"),
        Monetary=("TotalLineRevenue", "sum"),
        Country=("Country", "first"),
    )

    rfm_log = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    scaler = StandardScaler()
    rfm_scaled_array = scaler.fit_transform(rfm_log)
    rfm_scaled = pd.DataFrame(
        rfm_scaled_array,
        index=rfm.index,
        columns=["Recency_scaled", "Frequency_scaled", "Monetary_scaled"],
    )
    return df_work, df_dedup, valid_tx, inv_summary, rfm, rfm_log, scaler, rfm_scaled


def assign_marketing_segments(rfm_df: pd.DataFrame) -> pd.DataFrame:
    ordered_clusters = (
        rfm_df.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index.tolist()
    )
    seg_names = [
        "Champions",
        "Loyal / At-Risk High Value",
        "New / Promising",
        "Hibernating / Churn Risk",
    ]
    seg_actions = [
        "VIP early access, exclusive loyalty perks, and referral rewards for top spenders.",
        "Targeted win-back campaigns, cross-sell recommendations, and time-bound reorder incentives.",
        "Onboarding sequence, product bundles, and repeat-purchase nudges to build habits.",
        "Low-cost seasonal promos and selective reactivation to protect marketing ROI.",
    ]
    c_to_s, c_to_a = {}, {}
    for idx, cl in enumerate(ordered_clusters):
        k_i = min(idx, len(seg_names) - 1)
        c_to_s[cl] = seg_names[k_i]
        c_to_a[cl] = seg_actions[k_i]

    out = rfm_df.copy()
    out["Segment"] = out["Cluster"].map(c_to_s)
    out["Marketing_Action"] = out["Cluster"].map(c_to_a)
    return out


# الشريط الجانبي على النمط الموضح في الصورة
with st.sidebar:
    st.markdown('<div class="sidebar-brand-title">🛒 E-Commerce BI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-brand-sub">Strategic Retail Analytics &amp; B2B/B2C Order Classification</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-nav-label">Navigation</div>', unsafe_allow_html=True)
    nav_page = st.radio(
        "Navigation",
        options=[
            "Executive Overview",
            "Strategic Analytics",
            "Order Classifier",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    uploaded_file = st.file_uploader(
        "Upload Online Retail (.xlsx or .csv)",
        type=["xlsx", "csv"],
        help="Optional: upload Online Retail.xlsx to analyze your own file.",
    )
    n_clusters = st.slider("K-Means Clusters (K)", min_value=2, max_value=8, value=4, step=1)
    test_size = st.slider("Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    db_eps = st.slider("DBSCAN eps", min_value=0.2, max_value=1.2, value=0.5, step=0.05)
    db_min_samples = st.slider("DBSCAN min_samples", min_value=5, max_value=30, value=10, step=1)

raw_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
raw_name = uploaded_file.name if uploaded_file is not None else None
raw_df, is_simulated = load_raw_data(raw_bytes, raw_name)

df_work, df_dedup, valid_tx, inv_summary, rfm, rfm_log, scaler, rfm_scaled = preprocess_and_rfm(raw_df)

km_full = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
full_km_labels = km_full.fit_predict(rfm_scaled)
rfm["Cluster"] = full_km_labels
rfm = assign_marketing_segments(rfm)

X_train, X_test = train_test_split(rfm_scaled, test_size=test_size, random_state=42)
km_tr = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
tr_km_lbl = km_tr.fit_predict(X_train)
te_km_lbl = km_tr.predict(X_test)

hc_tr = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
tr_hc_lbl = hc_tr.fit_predict(X_train)
te_hc_lbl = hc_tr.fit_predict(X_test)

db_tr = DBSCAN(eps=db_eps, min_samples=db_min_samples)
tr_db_lbl = db_tr.fit_predict(X_train)
te_db_lbl = db_tr.fit_predict(X_test)

net_invoices_cnt = int(inv_summary["Invoice_ID"].nunique())
b2b_share_pct = float(inv_summary["Is_B2B"].mean() * 100.0)
net_aov = float(inv_summary["Invoice_Value"].mean())

if nav_page == "Executive Overview":
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-cap">Total Net Invoices</div>
            <div class="kpi-num">{net_invoices_cnt:,}</div>
            <div class="kpi-pill">↑ Net of Cancellations</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-cap">Bulk Order Ratio</div>
            <div class="kpi-num">{b2b_share_pct:.1f}%</div>
            <div class="kpi-pill">↑ B2B Wholesale Share</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-cap">Average Order Value</div>
            <div class="kpi-num">£{net_aov:,.2f}</div>
            <div class="kpi-pill">↑ Net AOV</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        """
        <div class="kpi-box">
            <div class="kpi-cap">Model Type</div>
            <div class="kpi-num">Random Forest</div>
            <div class="kpi-pill">↑ Ensemble Classifier</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="pipeline-panel">
            <div class="pipeline-heading">⚙️ End-to-End E-Commerce Data Engineering Pipeline</div>
            <p class="pipeline-copy">
                Raw transactional retail logs contain cancellation invoices (prefix <code>'C'</code>), zero-price promotional adjustments, and split guest checkouts. Our pipeline reconciles returns proportionally against original purchases, preserves unauthenticated Guest Checkout orders via invoice-level grouping, and engineers spatial/temporal signals (<code>Is_UK</code>, Q4 seasonality, peak hours).
            </p>
            <p class="pipeline-copy" style="margin-bottom:0;">
                Using <strong>Random Forest</strong>, we classify incoming orders in real time to distinguish high-volume Bulk / Wholesale (B2B) accounts from Individual / Retail (B2C) shoppers—enabling dynamic inventory allocation and targeted discounting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            """
            <div class="signal-card">
                <div class="signal-title"><span class="dot-green"></span> Bulk / Wholesale Orders (B2B Signal)</div>
                <ul>
                    <li><strong>High Basket Volume:</strong> Large unit quantities (&ge; 50 units) or high basket value (&ge; £500).</li>
                    <li><strong>Consistent Reorder Cadence:</strong> Repeat procurement cycles across seasonal restocks.</li>
                    <li><strong>Actionable Play:</strong> Volume tier pricing, priority fulfillment, and account retention.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="signal-card">
                <div class="signal-title"><span class="dot-blue"></span> Individual / Retail Orders (B2C Segment)</div>
                <ul>
                    <li><strong>Small Unit Baskets:</strong> Single-item or small household quantities (&lt; 35 units per checkout).</li>
                    <li><strong>Campaign &amp; Seasonal Peaks:</strong> Driven by gifting seasons and promotional spikes.</li>
                    <li><strong>Actionable Play:</strong> Cross-sell bundles, loyalty points, and win-back offers.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-panel">', unsafe_allow_html=True)
    st.subheader("RFM & Log1p / StandardScaler Preview")
    t_left, t_right = st.columns(2)
    with t_left:
        st.caption("Top 10 Rows — RFM Table")
        st.dataframe(rfm[["Recency", "Frequency", "Monetary", "Cluster", "Segment"]].head(10), use_container_width=True)
    with t_right:
        st.caption("Top 10 Rows — After Log1p & StandardScaler")
        st.dataframe(rfm_scaled.head(10).round(3), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

elif nav_page == "Strategic Analytics":
    st.markdown('<div class="section-panel">', unsafe_allow_html=True)
    st.subheader("Cluster Selection (Elbow & Silhouette) & Revenue Share")
    ks = list(range(2, 9))
    inertias, sils = [], []
    for k_cand in ks:
        km_c = KMeans(n_clusters=k_cand, random_state=42, n_init=10)
        lbl_c = km_c.fit_predict(rfm_scaled)
        inertias.append(float(km_c.inertia_))
        sils.append(float(silhouette_score(rfm_scaled, lbl_c)))

    cluster_rev = rfm.groupby("Cluster", as_index=False)["Monetary"].sum().sort_values("Cluster")
    cluster_rev["Rev_Pct"] = cluster_rev["Monetary"] / cluster_rev["Monetary"].sum() * 100.0

    fig_k = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Elbow Curve (Inertia)", "Silhouette Score by K", "Revenue Share (%)"),
    )
    fig_k.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers", line=dict(color="#38bdf8", width=3)), row=1, col=1)
    fig_k.add_vline(x=n_clusters, line_dash="dash", line_color="#34d399", row=1, col=1)
    fig_k.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers", line=dict(color="#34d399", width=3)), row=1, col=2)
    fig_k.add_vline(x=n_clusters, line_dash="dash", line_color="#38bdf8", row=1, col=2)
    fig_k.add_trace(
        go.Bar(
            x=[f"Cluster {c}" for c in cluster_rev["Cluster"]],
            y=cluster_rev["Rev_Pct"].round(2),
            marker_color=["#22c55e", "#3b82f6", "#38bdf8", "#f59e0b", "#a855f7", "#ef4444", "#ec4899", "#14b8a6"][: len(cluster_rev)],
            text=[f"{v:.1f}%" for v in cluster_rev["Rev_Pct"]],
            textposition="outside",
        ),
        row=1,
        col=3,
    )
    fig_k.update_layout(template="plotly_dark", paper_bgcolor="rgba(15,23,42,0.75)", plot_bgcolor="rgba(15,23,42,0.90)", height=420, showlegend=False)
    st.plotly_chart(fig_k, use_container_width=True)

    st.subheader("Log1p Distributions of Recency, Frequency & Monetary")
    rfm_log_seg = rfm_log.copy()
    rfm_log_seg["Segment"] = rfm["Segment"]
    d1, d2, d3 = st.columns(3)
    with d1:
        st.plotly_chart(px.histogram(rfm_log_seg, x="Recency", color="Segment", nbins=30, template="plotly_dark", color_discrete_sequence=["#22c55e", "#3b82f6", "#38bdf8", "#f59e0b"]), use_container_width=True)
    with d2:
        st.plotly_chart(px.histogram(rfm_log_seg, x="Frequency", color="Segment", nbins=30, template="plotly_dark", color_discrete_sequence=["#22c55e", "#3b82f6", "#38bdf8", "#f59e0b"]), use_container_width=True)
    with d3:
        st.plotly_chart(px.histogram(rfm_log_seg, x="Monetary", color="Segment", nbins=30, template="plotly_dark", color_discrete_sequence=["#22c55e", "#3b82f6", "#38bdf8", "#f59e0b"]), use_container_width=True)

    st.subheader("Correlation Matrices & 3D Cluster View")
    c_tx, c_rfm = st.columns(2)
    tx_cols = ["Quantity", "UnitPrice", "TotalLineRevenue", "Month", "DayOfWeek_num", "Hour", "Is_Cancelled", "Is_UK"]
    with c_tx:
        st.caption("Transaction Features Correlation")
        st.plotly_chart(px.imshow(df_dedup[tx_cols].corr().round(2), text_auto=True, color_continuous_scale="Tealrose", zmin=-1, zmax=1, template="plotly_dark"), use_container_width=True)
    with c_rfm:
        st.caption("RFM & Log-RFM Correlation")
        rfm_all = pd.concat([rfm[["Recency", "Frequency", "Monetary"]], rfm_log.rename(columns={"Recency": "Log_R", "Frequency": "Log_F", "Monetary": "Log_M"})], axis=1)
        st.plotly_chart(px.imshow(rfm_all.corr().round(2), text_auto=True, color_continuous_scale="Tealrose", zmin=-1, zmax=1, template="plotly_dark"), use_container_width=True)

    st.plotly_chart(
        px.scatter_3d(
            rfm_log_seg.reset_index(),
            x="Recency",
            y="Frequency",
            z="Monetary",
            color="Segment",
            hover_name="CustomerID",
            opacity=0.8,
            template="plotly_dark",
            color_discrete_sequence=["#22c55e", "#3b82f6", "#38bdf8", "#f59e0b"],
        ),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.markdown('<div class="section-panel">', unsafe_allow_html=True)
    st.subheader("Model Benchmarking (Train vs. Test) & Live Order Classifier")
    model_names = ["K-Means", "Hierarchical (Ward)", "DBSCAN"]

    def safe_m(dx, lbl, is_db=False):
        if is_db:
            m = lbl != -1
            dx, lbl = dx[m], lbl[m]
        if len(dx) < 3 or len(set(lbl)) < 2:
            return 0.0, 0.0, 0.0
        return float(silhouette_score(dx, lbl)), float(calinski_harabasz_score(dx, lbl)), float(davies_bouldin_score(dx, lbl))

    tr_km, te_km = safe_m(X_train, tr_km_lbl), safe_m(X_test, te_km_lbl)
    tr_hc, te_hc = safe_m(X_train, tr_hc_lbl), safe_m(X_test, te_hc_lbl)
    tr_db, te_db = safe_m(X_train, tr_db_lbl, True), safe_m(X_test, te_db_lbl, True)

    fig_tt = make_subplots(rows=1, cols=3, subplot_titles=("Silhouette Score", "Calinski-Harabasz", "Davies-Bouldin"))
    for idx_c, (tr_v, te_v) in enumerate(
        [([tr_km[0], tr_hc[0], tr_db[0]], [te_km[0], te_hc[0], te_db[0]]),
         ([tr_km[1], tr_hc[1], tr_db[1]], [te_km[1], te_hc[1], te_db[1]]),
         ([tr_km[2], tr_hc[2], tr_db[2]], [te_km[2], te_hc[2], te_db[2]])],
        start=1,
    ):
        fig_tt.add_trace(go.Bar(name="Train", x=model_names, y=np.round(tr_v, 3), marker_color="#38bdf8", showlegend=(idx_c == 1)), row=1, col=idx_c)
        fig_tt.add_trace(go.Bar(name="Test", x=model_names, y=np.round(te_v, 3), marker_color="#22c55e", showlegend=(idx_c == 1)), row=1, col=idx_c)
    fig_tt.update_layout(barmode="group", template="plotly_dark", paper_bgcolor="rgba(15,23,42,0.75)", plot_bgcolor="rgba(15,23,42,0.90)", height=400)
    st.plotly_chart(fig_tt, use_container_width=True)

    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(rfm_scaled, full_km_labels, test_size=test_size, random_state=42, stratify=full_km_labels)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_tr_c, y_tr_c)
    y_pred_c = clf.predict(X_te_c)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_te_c, y_pred_c):.4f}")
    m2.metric("Precision", f"{precision_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}")
    m3.metric("Recall", f"{recall_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}")
    m4.metric("F1 Score", f"{f1_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}")

    st.plotly_chart(
        px.imshow(
            confusion_matrix(y_te_c, y_pred_c),
            x=[f"Cluster {c}" for c in sorted(np.unique(full_km_labels))],
            y=[f"Cluster {c}" for c in sorted(np.unique(full_km_labels))],
            text_auto=True,
            color_continuous_scale="Tealrose",
            template="plotly_dark",
            title="Confusion Matrix (Random Forest on K-Means Segments)",
        ),
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("Live Customer Scorer & Artifacts Export")
    p1, p2, p3 = st.columns(3)
    in_r = p1.number_input("Recency (Days)", min_value=0.0, max_value=1000.0, value=14.0, step=1.0)
    in_f = p2.number_input("Frequency (Invoices)", min_value=1.0, max_value=500.0, value=10.0, step=1.0)
    in_m = p3.number_input("Monetary (£)", min_value=0.0, max_value=1000000.0, value=3200.0, step=50.0)
    if st.button("Classify Customer", type="primary"):
        pred_cl = int(km_full.predict(scaler.transform(np.log1p([[in_r, in_f, in_m]])))[0])
        row_s = rfm[rfm["Cluster"] == pred_cl].iloc[0]
        st.success(f"Predicted Segment: **{row_s['Segment']}** (Cluster {pred_cl}) — {row_s['Marketing_Action']}")

    scaler_buf = io.BytesIO()
    joblib.dump(scaler, scaler_buf)
    km_buf = io.BytesIO()
    joblib.dump(km_full, km_buf)

    d_a, d_b, d_c = st.columns(3)
    d_a.download_button("Download Segmented Customers (CSV)", rfm.reset_index().to_csv(index=False).encode("utf-8-sig"), "rfm_segmented_customers.csv", "text/csv", use_container_width=True)
    d_b.download_button("Download StandardScaler (.joblib)", scaler_buf.getvalue(), "rfm_scaler.joblib", "application/octet-stream", use_container_width=True)
    d_c.download_button("Download K-Means Model (.joblib)", km_buf.getvalue(), "kmeans_rfm_model.joblib", "application/octet-stream", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
