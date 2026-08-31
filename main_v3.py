import io
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="Evaluasi Cluster",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --accent: #16c79a;
        --accent-2: #6366f1;
        --accent-soft: rgba(22,199,154,.12);
        --border-soft: rgba(128,128,128,.20);
    }

    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid var(--border-soft);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 4px 18px 4px;
    }

    .brand-icon {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #16c79a, #6366f1);
        color: white;
        font-size: 20px;
        box-shadow: 0 7px 22px rgba(22,199,154,.20);
    }

    .brand-title {
        font-weight: 800;
        font-size: 15px;
        line-height: 1.1;
    }

    .brand-subtitle {
        font-size: 10px;
        opacity: .62;
        margin-top: 3px;
    }

    .sidebar-label {
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .10em;
        opacity: .52;
        margin: 10px 0 7px 3px;
    }

    .hero {
        border: 1px solid var(--border-soft);
        border-radius: 18px;
        padding: 22px 24px;
        margin-bottom: 18px;
        background:
            linear-gradient(135deg, var(--accent-soft), transparent 48%),
            var(--secondary-background-color);
    }

    .hero-kicker {
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .12em;
        color: var(--accent);
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .hero h1 {
        font-size: 29px;
        margin: 0;
        line-height: 1.15;
        letter-spacing: -.02em;
    }

    .hero p {
        margin: 8px 0 0;
        opacity: .68;
        font-size: 13px;
        max-width: 820px;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: var(--accent-soft);
        color: var(--accent);
        font-size: 11px;
        font-weight: 800;
        margin-top: 13px;
    }

    .section-title {
        display: flex;
        align-items: center;
        gap: 9px;
        margin: 22px 0 10px;
    }

    .section-number {
        width: 25px;
        height: 25px;
        border-radius: 7px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: var(--accent-soft);
        color: var(--accent);
        font-size: 11px;
        font-weight: 900;
    }

    .section-text {
        font-size: 17px;
        font-weight: 800;
    }

    .card {
        border: 1px solid var(--border-soft);
        border-radius: 14px;
        padding: 15px 16px;
        background: var(--secondary-background-color);
    }

    .metric-label {
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: .08em;
        opacity: .55;
        font-weight: 800;
    }

    .metric-value {
        font-size: 23px;
        font-weight: 850;
        margin-top: 4px;
        letter-spacing: -.02em;
    }

    .metric-help {
        font-size: 10px;
        opacity: .52;
        margin-top: 2px;
    }

    .method-tag {
        display: inline-block;
        font-size: 10px;
        font-weight: 850;
        letter-spacing: .06em;
        padding: 4px 8px;
        border-radius: 6px;
        background: var(--accent-soft);
        color: var(--accent);
        margin-bottom: 7px;
    }

    .note {
        border-left: 3px solid var(--accent);
        padding: 9px 12px;
        border-radius: 0 9px 9px 0;
        background: var(--accent-soft);
        font-size: 12px;
        line-height: 1.55;
        margin: 8px 0;
    }

    .small-muted {
        font-size: 11px;
        opacity: .58;
    }

    div[data-testid="stFileUploader"] {
        border: 1px dashed var(--border-soft);
        border-radius: 14px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }

    .footer {
        text-align: center;
        opacity: .42;
        font-size: 10px;
        padding-top: 25px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================

def convert_harga(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    match = re.findall(r"[\d,.]+", text)
    if not match:
        return np.nan

    number = match[0]

    if "," in number and "." in number:
        if number.rfind(",") > number.rfind("."):
            number = number.replace(".", "").replace(",", ".")
        else:
            number = number.replace(",", "")
    elif "," in number:
        parts = number.split(",")
        number = (
            number.replace(",", ".")
            if len(parts[-1]) <= 2
            else number.replace(",", "")
        )
    elif "." in number:
        parts = number.split(".")
        if len(parts[-1]) == 3:
            number = number.replace(".", "")

    try:
        number = float(number)
    except ValueError:
        return np.nan

    lower = text.lower()
    if "miliar" in lower:
        return number * 1_000_000_000
    if "juta" in lower:
        return number * 1_000_000

    return number


def convert_luas(value):
    if pd.isna(value):
        return np.nan

    text = (
        str(value)
        .replace("m²", "")
        .replace("m2", "")
        .replace("-", "")
        .strip()
    )

    if not text:
        return np.nan

    match = re.findall(r"[\d,.]+", text)
    if not match:
        return np.nan

    try:
        return float(match[0].replace(",", "."))
    except ValueError:
        return np.nan


def remove_outliers_iqr(data, columns):
    q1 = data[columns].quantile(.25)
    q3 = data[columns].quantile(.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = ~(
        (data[columns] < lower) |
        (data[columns] > upper)
    ).any(axis=1)

    return data.loc[mask].copy()


def evaluate(X, labels):
    return {
        "Silhouette": silhouette_score(X, labels),
        "DBI": davies_bouldin_score(X, labels),
        "CHI": calinski_harabasz_score(X, labels),
    }


def section(number, title):
    st.markdown(
        f"""
        <div class="section-title">
            <span class="section-number">{number:02d}</span>
            <span class="section-text">{title}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, help_text=""):
    st.markdown(
        f"""
        <div class="card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def cluster_plot(data, labels, title, cmap):
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    scatter = ax.scatter(
        data["Luas Tanah"],
        data["Luas Bangunan"],
        c=labels,
        cmap=cmap,
        s=22,
        alpha=.85,
    )

    handles, _ = scatter.legend_elements()
    ax.legend(
        handles,
        [f"Cluster {i}" for i in sorted(np.unique(labels))],
        title="Cluster",
        fontsize=8,
        title_fontsize=8,
        loc="upper left",
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Luas Tanah")
    ax.set_ylabel("Luas Bangunan")
    ax.grid(alpha=.16)
    fig.tight_layout()
    return fig


def cluster_plot_3d(data, labels, title):
    """
    Visualisasi 3D interaktif.
    Plotly Scatter3d menggunakan WebGL, sehingga rendering grafik
    dilakukan oleh browser dan dapat memanfaatkan GPU perangkat.
    Data clustering tetap menggunakan seluruh data; optimasi hanya
    berada pada tahap visualisasi.
    """
    plot_df = data[["Harga", "Luas Tanah", "Luas Bangunan"]].copy()
    plot_df["Cluster"] = np.asarray(labels)

    fig = go.Figure()

    # Warna diskrit dibuat konsisten untuk Cluster 0, 1, 2.
    palette = ["#4c1d95", "#0f9f9a", "#facc15", "#ef4444", "#2563eb", "#ec4899"]

    for cluster in sorted(plot_df["Cluster"].unique()):
        part = plot_df[plot_df["Cluster"] == cluster]
        color = palette[int(cluster) % len(palette)]

        fig.add_trace(
            go.Scatter3d(
                x=part["Luas Tanah"],
                y=part["Luas Bangunan"],
                z=part["Harga"],
                mode="markers",
                name=f"Cluster {cluster}",
                marker=dict(
                    size=4,
                    color=color,
                    opacity=0.72,
                ),
                customdata=np.column_stack([
                    part["Harga"].to_numpy(),
                    part["Luas Tanah"].to_numpy(),
                    part["Luas Bangunan"].to_numpy(),
                ]),
                hovertemplate=(
                    "<b>Cluster %{fullData.name}</b><br>"
                    "Harga: Rp %{customdata[0]:,.0f}<br>"
                    "Luas Tanah: %{customdata[1]:,.0f} m²<br>"
                    "Luas Bangunan: %{customdata[2]:,.0f} m²"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=650,
        margin=dict(l=0, r=0, t=55, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="center",
            x=0.5,
        ),
        scene=dict(
            xaxis=dict(
                title="Luas Tanah (m²)",
                showgrid=True,
                zeroline=False,
            ),
            yaxis=dict(
                title="Luas Bangunan (m²)",
                showgrid=True,
                zeroline=False,
            ),
            zaxis=dict(
                title="Harga (Rp)",
                showgrid=True,
                zeroline=False,
                tickformat=",.0f",
            ),
            camera=dict(
                eye=dict(x=1.55, y=1.55, z=1.15)
            ),
        ),
        uirevision="cluster-3d",
    )

    return fig


def evaluation_chart(results, metric):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.bar(results["Metode"], results[metric])
    ax.set_title(metric, fontsize=11, fontweight="bold")
    ax.set_ylabel("Nilai")
    ax.grid(axis="y", alpha=.16)
    fig.tight_layout()
    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">⌂</div>
            <div>
                <div class="brand-title">Evaluasi Cluster</div>
                <div class="brand-subtitle">Sistem Evaluasi Clustering Properti Kota Medan</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-label">ALUR ANALISIS</div>',
        unsafe_allow_html=True,
    )

    nav = st.radio(
        "Navigasi",
        [
            "Upload Dataset",
            "Preview Dataset",
            "Preprocessing",
            "Pemilihan Fitur",
            "Standardisasi Data",
            "Evaluasi",
            "Hasil Clustering",
            "Karakteristik Cluster",
            "Visualisasi Cluster",
        ],
        label_visibility="collapsed",
    )

    st.divider()

# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Sistem Cluster</div>
        <h1>Clustering Pasar Properti Kota Medan</h1>
        <p>
            Analisis pengelompokan data properti menggunakan K-Means
            dan Gaussian Mixture Model untuk membantu membentuk
            segmen pasar berdasarkan karakteristik properti.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SESSION STATE
# ============================================================

if "df_raw" not in st.session_state:
    st.session_state.df_raw = None

if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

if "X_scaled" not in st.session_state:
    st.session_state.X_scaled = None

if "df_result" not in st.session_state:
    st.session_state.df_result = None

if "results" not in st.session_state:
    st.session_state.results = None

if "kmeans_model" not in st.session_state:
    st.session_state.kmeans_model = None

if "gmm_model" not in st.session_state:
    st.session_state.gmm_model = None

# ============================================================
# 01 UPLOAD
# ============================================================

section(1, "Upload Dataset")

uploaded = st.file_uploader(
    "Masukkan dataset Excel",
    type=["xlsx"],
    help="Gunakan file .xlsx yang berisi data properti.",
)

if uploaded is not None:
    df = pd.read_excel(uploaded)
    df.columns = df.columns.astype(str).str.strip()

    required = [
        "Harga",
        "Luas Tanah",
        "Luas Bangunan",
        "Tipe Properti",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        st.error("Kolom tidak ditemukan: " + ", ".join(missing))
        st.stop()

    st.session_state.df_raw = df

if st.session_state.df_raw is None:
    st.info("Upload dataset untuk memulai analisis.")
    st.stop()

df_raw = st.session_state.df_raw

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Total Records", f"{len(df_raw):,}".replace(",", "."), "Data setelah upload")
with c2:
    metric_card("Kolom", len(df_raw.columns), "Atribut pada dataset")
with c3:
    metric_card("Fitur Model", 3, "Harga, Luas Tanah, Luas Bangunan")
with c4:
    metric_card("Jumlah Cluster", 3, "K yang digunakan pada penelitian")

# ============================================================
# 02 PREVIEW
# ============================================================

section(2, "Preview Dataset")
st.dataframe(df_raw.head(15), use_container_width=True, height=330)

# ============================================================
# 03 PREPROCESSING
# ============================================================

section(3, "Preprocessing / Cleaning Data")

df = df_raw.copy()
df["Harga"] = df["Harga"].apply(convert_harga)
df["Luas Tanah"] = df["Luas Tanah"].apply(convert_luas)
df["Luas Bangunan"] = df["Luas Bangunan"].apply(convert_luas)

# Tanah tanpa bangunan direpresentasikan sebagai 0.
df["Luas Bangunan"] = df["Luas Bangunan"].fillna(0)

n_initial = len(df)

df_clean = df.dropna(
    subset=["Harga", "Luas Tanah"]
).copy()

n_missing = len(df_clean)

df_clean = remove_outliers_iqr(
    df_clean,
    ["Harga", "Luas Tanah", "Luas Bangunan"],
)

n_final = len(df_clean)

st.session_state.df_clean = df_clean

s1, s2, s3, s4 = st.columns(4)
with s1:
    metric_card("Data Awal", f"{n_initial:,}".replace(",", "."), "Sebelum cleaning")
with s2:
    metric_card("Setelah Missing", f"{n_missing:,}".replace(",", "."), "Harga & Luas Tanah valid")
with s3:
    metric_card("Outlier Dihapus", f"{n_missing-n_final:,}".replace(",", "."), "Metode IQR")
with s4:
    metric_card("Data Akhir", f"{n_final:,}".replace(",", "."), "Digunakan untuk clustering")

st.markdown(
    """
    <div class="note">
        Luas Bangunan yang kosong diperlakukan sebagai 0 untuk
        merepresentasikan properti tanah tanpa bangunan. Data dengan
        Harga atau Luas Tanah yang tidak tersedia tidak digunakan.
        Outlier pada tiga fitur numerik ditangani menggunakan IQR.
    </div>
    """,
    unsafe_allow_html=True,
)

st.dataframe(df_clean.head(15), use_container_width=True, height=300)

# ============================================================
# 04 PEMILIHAN FITUR
# ============================================================

section(4, "Pemilihan Fitur")

feature_cols = ["Harga", "Luas Tanah", "Luas Bangunan"]

st.markdown(
    """
    <div class="card">
        <span class="method-tag">FITUR CLUSTERING</span>
        <br>
        <b>Harga</b> · <b>Luas Tanah</b> · <b>Luas Bangunan</b>
        <div class="small-muted" style="margin-top:7px;">
            Tipe Properti dan Lokasi digunakan sebagai informasi
            pendukung, bukan sebagai fitur numerik clustering.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

df_model = df_clean[feature_cols].copy()
st.dataframe(df_model.head(10), use_container_width=True, height=250)

# ============================================================
# 05 STANDARDISASI
# ============================================================

section(5, "Standardisasi Data")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_model)

st.session_state.X_scaled = X_scaled

df_scaled = pd.DataFrame(
    X_scaled,
    columns=["Harga", "Luas_Tanah", "Luas_Bangunan"],
    index=df_model.index,
)

c1, c2, c3 = st.columns(3)
with c1:
    metric_card("Mean", "≈ 0", "Setelah StandardScaler")
with c2:
    metric_card("Std", "≈ 1", "Setelah StandardScaler")
with c3:
    metric_card("Metode", "Z-Score", "StandardScaler")

st.dataframe(
    df_scaled.head(10),
    use_container_width=True,
    height=300,
)

# ============================================================
# 06 KONFIGURASI & EVALUASI
# ============================================================

section(6, "Konfigurasi & Evaluasi")

left, right = st.columns([1, 2])

with left:
    k = st.number_input(
        "Jumlah Cluster (K)",
        min_value=2,
        max_value=6,
        value=3,
        step=1,
    )

    st.markdown(
        """
        <div class="note">
            <b>K = 3.</b><br>
            Tiga cluster digunakan untuk membentuk cluster
            ekonomis, menengah, dan mewah berdasarkan karakteristik
            rata-rata masing-masing cluster.
        </div>
        """,
        unsafe_allow_html=True,
    )

    run = st.button(
        "▶  Jalankan Clustering",
        type="primary",
        use_container_width=True,
    )

if run:
    # K-Means
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
    )
    labels_km = kmeans.fit_predict(X_scaled)

    # GMM MODEL AWAL: covariance_type = "full"
    gmm = GaussianMixture(
        n_components=k,
        random_state=42,
        covariance_type="full",
    )
    labels_gmm = gmm.fit_predict(X_scaled)

    km_eval = evaluate(X_scaled, labels_km)
    gmm_eval = evaluate(X_scaled, labels_gmm)

    results = pd.DataFrame({
        "Metode": ["K-Means", "GMM"],
        "Silhouette": [km_eval["Silhouette"], gmm_eval["Silhouette"]],
        "DBI": [km_eval["DBI"], gmm_eval["DBI"]],
        "CHI": [km_eval["CHI"], gmm_eval["CHI"]],
    })

    df_result = df_clean.copy()
    df_result["Cluster_KMeans"] = labels_km
    df_result["Cluster_GMM"] = labels_gmm

    st.session_state.kmeans_model = kmeans
    st.session_state.gmm_model = gmm
    st.session_state.results = results
    st.session_state.df_result = df_result

# ============================================================
# HASIL EVALUASI
# ============================================================

if st.session_state.results is not None:
    results = st.session_state.results

    st.subheader("Hasil Evaluasi")

    styled = results.style.format({
        "Silhouette": "{:.4f}",
        "DBI": "{:.4f}",
        "CHI": "{:.4f}",
    })

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=115,
    )

    st.markdown(
        """
        <div class="small-muted">
            Silhouette dan CHI semakin besar semakin baik,
            sedangkan DBI semakin kecil semakin baik.
        </div>
        """,
        unsafe_allow_html=True,
    )

    p1, p2, p3 = st.columns(3)

    with p1:
        fig = evaluation_chart(results, "Silhouette")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with p2:
        fig = evaluation_chart(results, "DBI")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with p3:
        fig = evaluation_chart(results, "CHI")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Highlight metode terbaik berdasarkan tiga metrik
    km = results.iloc[0]
    gm = results.iloc[1]

    if (
        km["Silhouette"] > gm["Silhouette"]
        and km["DBI"] < gm["DBI"]
        and km["CHI"] > gm["CHI"]
    ):
        st.success("K-Means adalah metode terbaik.")
    else:
        st.success("GMM adalah metode terbaik.")

# ============================================================
# 07 HASIL CLUSTERING
# ============================================================

section(7, "Hasil Clustering")

if st.session_state.df_result is None:
    st.info("Jalankan clustering terlebih dahulu.")
else:
    df_result = st.session_state.df_result

    st.dataframe(
        df_result.head(25),
        use_container_width=True,
        height=420,
    )

    c1, c2 = st.columns(2)

    km_count = (
        df_result["Cluster_KMeans"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Data")
    )

    gmm_count = (
        df_result["Cluster_GMM"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Data")
    )

    with c1:
        st.markdown("**Distribusi K-Means**")
        st.dataframe(km_count, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("**Distribusi GMM**")
        st.dataframe(gmm_count, use_container_width=True, hide_index=True)

# ============================================================
# 08 KARAKTERISTIK CLUSTER
# ============================================================

section(8, "Karakteristik Cluster")

if st.session_state.df_result is not None:
    df_result = st.session_state.df_result

    km_summary = (
        df_result.groupby("Cluster_KMeans")[feature_cols]
        .mean()
        .sort_values("Harga")
    )

    gmm_summary = (
        df_result.groupby("Cluster_GMM")[feature_cols]
        .mean()
        .sort_values("Harga")
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**K-Means**")
        st.dataframe(
            km_summary.style.format("{:,.2f}"),
            use_container_width=True,
        )

    with c2:
        st.markdown("**GMM**")
        st.dataframe(
            gmm_summary.style.format("{:,.2f}"),
            use_container_width=True,
        )

    if len(km_summary) == 3:
        order = km_summary.index.tolist()
        st.write(
            f"**Pemetaan K-Means:** Cluster {order[0]} = Ekonomis · "
            f"Cluster {order[1]} = Menengah · Cluster {order[2]} = Mewah"
        )

    if len(gmm_summary) == 3:
        order = gmm_summary.index.tolist()
        st.write(
            f"**Pemetaan GMM:** Cluster {order[0]} = Ekonomis · "
            f"Cluster {order[1]} = Menengah · Cluster {order[2]} = Mewah"
        )

# ============================================================
# 09 VISUALISASI 3D
# ============================================================

section(9, "Visualisasi Perbandingan Cluster")

if st.session_state.df_result is not None:
    df_result = st.session_state.df_result

    st.markdown(
        """
        <div class="note">
            <b>Visualisasi 3D:</b> sumbu X menunjukkan <b>Luas Tanah</b>,
            sumbu Y menunjukkan <b>Luas Bangunan</b>, dan sumbu Z menunjukkan
            <b>Harga</b>. Grafik bersifat interaktif sehingga dapat diputar,
            diperbesar, dan diarahkan ke titik tertentu untuk melihat detail
            properti.
            <br><br>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Mode ringan hanya mengurangi jumlah titik yang DIGAMBAR.
    # Data asli dan hasil clustering tidak pernah dikurangi.
    light_mode = st.checkbox(
        "Mode ringan untuk visualisasi 3D",
        value=False,
        help=(
            "Jika aktif, titik yang ditampilkan dibatasi secara deterministik "
            "agar interaksi 3D lebih ringan. Perhitungan clustering tetap "
            "menggunakan seluruh data."
        ),
    )

    if light_mode and len(df_result) > 2500:
        rng = np.random.default_rng(42)
        visual_idx = rng.choice(
            len(df_result),
            size=2500,
            replace=False,
        )
        visual_df = df_result.iloc[np.sort(visual_idx)].copy()
        st.caption(
            f"Mode ringan aktif: menampilkan 2.500 dari "
            f"{len(df_result):,} titik. Hasil clustering tidak berubah."
        )
    else:
        visual_df = df_result
        st.caption(
            f"Menampilkan seluruh {len(df_result):,} data hasil clustering."
        )

    v1, v2 = st.columns(2)

    with v1:
        st.markdown("**K-Means**")
        fig_3d_km = cluster_plot_3d(
            visual_df,
            visual_df["Cluster_KMeans"],
            "K-Means — Harga × Luas Tanah × Luas Bangunan",
        )
        st.plotly_chart(
            fig_3d_km,
            use_container_width=True,
            theme="streamlit",
            key="plot_3d_kmeans",
        )

    with v2:
        st.markdown("**GMM**")
        fig_3d_gmm = cluster_plot_3d(
            visual_df,
            visual_df["Cluster_GMM"],
            "GMM — Harga × Luas Tanah × Luas Bangunan",
        )
        st.plotly_chart(
            fig_3d_gmm,
            use_container_width=True,
            theme="streamlit",
            key="plot_3d_gmm",
        )

    st.markdown(
        """
        <div class="small-muted">
            Tips: klik dan geser grafik untuk memutar sudut pandang,
            scroll untuk zoom, dan arahkan kursor ke titik untuk melihat
            Harga, Luas Tanah, Luas Bangunan, serta cluster.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# DOWNLOAD
# ============================================================

section(10, "Export Hasil")

if st.session_state.df_result is not None:
    df_result = st.session_state.df_result
    results = st.session_state.results

    c1, c2 = st.columns(2)

    csv_data = df_result.to_csv(
        index=False
    ).encode("utf-8-sig")

    with c1:
        st.download_button(
            "⬇ Download CSV",
            data=csv_data,
            file_name="hasil_clustering_properti.csv",
            mime="text/csv",
            use_container_width=True,
        )

    buffer = io.BytesIO()

    km_summary = (
        df_result.groupby("Cluster_KMeans")[feature_cols]
        .mean()
        .sort_values("Harga")
    )

    gmm_summary = (
        df_result.groupby("Cluster_GMM")[feature_cols]
        .mean()
        .sort_values("Harga")
    )

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl",
    ) as writer:
        df_result.to_excel(
            writer,
            index=False,
            sheet_name="Hasil Clustering",
        )
        results.to_excel(
            writer,
            index=False,
            sheet_name="Evaluasi",
        )
        km_summary.to_excel(
            writer,
            sheet_name="Karakteristik KMeans",
        )
        gmm_summary.to_excel(
            writer,
            sheet_name="Karakteristik GMM",
        )

    with c2:
        st.download_button(
            "⬇ Download Excel",
            data=buffer.getvalue(),
            file_name="hasil_clustering_properti.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            use_container_width=True,
        )

st.markdown(
    '<div class="footer">Evaluasi Cluster · K-Means & Gaussian Mixture Model · Kota Medan</div>',
    unsafe_allow_html=True,
)
