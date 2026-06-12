# =============================================================================
# STREAMLIT APP
# Prediksi Harga Cabai Menggunakan STL + XGBoost
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

from statsmodels.tsa.seasonal import STL
from datetime import timedelta

import plotly.graph_objects as go

# =============================================================================
# KONFIGURASI HALAMAN
# =============================================================================
st.set_page_config(
    page_title="Prediksi Harga Cabai",
    page_icon="🌶️",
    layout="wide"
)

# =============================================================================
# CUSTOM CSS
# =============================================================================
st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 5rem;
    padding-bottom: 2rem;
}

/* HEADER */
.header-box {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    padding: 38px 20px;
    border-radius: 24px;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08);
}

.header-title {
    color: white;
    font-size: 40px;
    font-weight: 700;
    margin-bottom: 10px;
}

.header-subtitle {
    color: rgba(255,255,255,0.9);
    font-size: 17px;
    font-weight: 400;
}

/* CARD METRIK */
.metric-card {
    background: transparent;
    padding: 24px;
    border-radius: 12px;
    border: 1.5px solid rgba(239, 68, 68, 0.4);
    text-align: center;
    transition: all 0.3s ease;
    backdrop-filter: blur(4px);
}

.metric-card:hover {
    border-color: rgba(239, 68, 68, 0.9);
    transform: translateY(-2px);
}

.metric-title {
    font-size: 18px;
    font-weight: 500;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.metric-value {
    font-size: 38px;
    font-weight: 700;
    color: #ef4444;
    text-shadow: 0 0 15px rgba(239, 68, 68, 0.4);
    line-height: 1;
}

.metric-unit {
    font-size: 20px;
    font-weight: 300;
    color: #9ca3af;
}



</style>
""", unsafe_allow_html=True)

# =============================================================================
# HEADER
# =============================================================================
st.markdown("""
<div class="header-box">
<div class="header-title">
Sistem Prediksi Harga Cabai
</div>
<div class="header-subtitle">
Analisis dan Prediksi Harga Cabai Menggunakan Machine Learning
</div>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR
# =============================================================================
st.sidebar.title("⚙️ Pengaturan Prediksi")

komoditas = st.sidebar.selectbox(
    "Pilih Komoditas",
    [
        "Cabai Rawit Merah",
        "Cabai Merah Keriting",
        "Cabai Merah Besar"
    ]
)

jumlah_hari = st.sidebar.slider(
    "Rentang Prediksi (Hari)",
    min_value=1,
    max_value=30,
    value=7
)

# =============================================================================
# FUNGSI LOAD MODEL
# =============================================================================
@st.cache_resource
def load_model(path):
    return joblib.load(path)

# =============================================================================
# LOAD FILE MODEL
# =============================================================================
nama_file = komoditas.lower().replace(" ", "_")

model = load_model(
    f"model_streamlit/model_{nama_file}.pkl"
)

scaler = load_model(
    f"model_streamlit/scaler_{nama_file}.pkl"
)

with open(
    f"model_streamlit/features_{nama_file}.json",
    "r"
) as f:

    fitur_model = json.load(f)

# =============================================================================
# LOAD DATA HISTORIS
# =============================================================================
df = pd.read_csv("data/data_cabai.csv")

df['tanggal'] = pd.to_datetime(df['tanggal'])

df_kom = (
    df[df['komoditas'] == komoditas]
    .sort_values('tanggal')
    .set_index('tanggal')
)

# =============================================================================
# LOAD HASIL EVALUASI
# =============================================================================
try:

    hasil_eval = pd.read_csv(
        f"model_streamlit/hasil_{nama_file}.csv"
    )

except:

    hasil_eval = pd.DataFrame()

# =============================================================================
# METRIK MODEL
# =============================================================================
try:

    mae_model = hasil_eval['Abs_Error'].mean()

    rmse_model = np.sqrt(
        np.mean(
            (hasil_eval['Error']) ** 2
        )
    )

    mape_model = (
        np.mean(
            np.abs(
                hasil_eval['Error'] /
                hasil_eval['Aktual']
            )
        ) * 100
    )

except:

    mae_model = 0
    rmse_model = 0
    mape_model = 0

# =============================================================================
# SIMULASI PREDIKSI MASA DEPAN
# =============================================================================
history = df_kom.copy()

future_predictions = []

for i in range(jumlah_hari):

    window_data = history.tail(365).copy()

    # STL decomposition
    stl = STL(
        window_data['harga'],
        period=7,
        robust=True
    )

    res = stl.fit()

    harga_ser = window_data['harga']

    tanggal_hari_ini = window_data.index[-1]

    # =========================================================================
    # FEATURE ENGINEERING
    # =========================================================================
    row_feat = {

        'trend_today': res.trend.iloc[-1],
        'seasonal_today': res.seasonal.iloc[-1],
        'resid_today': res.resid.iloc[-1],

        'day_of_week': tanggal_hari_ini.dayofweek,

        'is_weekend':
            1 if tanggal_hari_ini.dayofweek >= 5 else 0
    }

    # Lag Features
    for lag in [1, 3, 7]:

        row_feat[f'lag_{lag}'] = (
            harga_ser.iloc[-(lag+1)]
        )

    # Rolling Features
    for w in [7, 14]:

        roll_ser = harga_ser.tail(w)

        row_feat[f'rolling_mean_{w}'] = (
            roll_ser.mean()
        )

        row_feat[f'rolling_std_{w}'] = (
            roll_ser.std()
        )

        row_feat[f'rolling_max_{w}'] = (
            roll_ser.max()
        )

    # =========================================================================
    # PREDIKSI
    # =========================================================================
    x_pred = pd.DataFrame([row_feat])

    x_pred = x_pred[fitur_model]

    x_scaled = scaler.transform(x_pred)

    prediksi = model.predict(x_scaled)[0]

    next_date = tanggal_hari_ini + timedelta(days=1)

    future_predictions.append({
        'Tanggal': next_date,
        'Prediksi': round(prediksi, 2)
    })

    # Tambahkan hasil prediksi ke history
    new_row = pd.DataFrame({
        'harga': [prediksi]
    }, index=[next_date])

    history = pd.concat([
        history,
        new_row
    ])

# =============================================================================
# DATAFRAME HASIL PREDIKSI
# =============================================================================
df_future = pd.DataFrame(future_predictions)

# =============================================================================
# TABS
# =============================================================================
tab1, tab2, tab3 = st.tabs([
    "📈 Prediksi Harga",
    "📊 Informasi Model",
    "📉 Histori Harga"
])

# =============================================================================
# TAB 1 - PREDIKSI HARGA (SIDE BY SIDE)
# =============================================================================
with tab1:

    st.subheader(
        f"Prediksi Harga {komoditas}"
    )

    # =========================================================================
    # LAYOUT 2 KOLOM
    # =========================================================================
    left_col, right_col = st.columns(
        [1.7, 1]
    )

    # =========================================================================
    # KOLOM KIRI -> GRAFIK
    # =========================================================================
    with left_col:

        # =============================================================
        # DATA HISTORIS 30 HARI TERAKHIR
        # =============================================================
        hist_30 = df_kom.tail(30)

        # =============================================================
        # GABUNGKAN TITIK TERAKHIR HISTORI + PREDIKSI
        # =============================================================
        df_connect = pd.concat([
            pd.DataFrame({
                'Tanggal': [hist_30.index[-1]],
                'Prediksi': [hist_30['harga'].iloc[-1]]
            }),
            df_future
        ])

        # =============================================================
        # SMOOTH TREND
        # =============================================================
        smooth_pred = (
            df_connect['Prediksi']
            .rolling(
                window=3,
                center=True,
                min_periods=1
            )
            .mean()
        )

        # =============================================================
        # FIGURE
        # =============================================================
        fig = go.Figure()

        # =============================================================
        # AREA MASA DEPAN
        # =============================================================
        fig.add_vrect(

            x0=df_future['Tanggal'].min(),
            x1=df_future['Tanggal'].max(),

            fillcolor="rgba(239,68,68,0.04)",

            line_width=0,

            layer="below"
        )

        # =============================================================
        # GARIS HISTORIS
        # =============================================================
        fig.add_trace(go.Scatter(

            x=hist_30.index,
            y=hist_30['harga'],

            mode='lines+markers',

            name='Historis',

            line=dict(
                color='rgba(75,85,99,0.95)',
                width=2.5
            ),

            marker=dict(
                size=5,
                color='rgba(75,85,99,1)'
            )
        ))

        # =============================================================
        # GARIS PREDIKSI
        # =============================================================
        fig.add_trace(go.Scatter(

            x=df_connect['Tanggal'],
            y=df_connect['Prediksi'],

            mode='lines+markers',

            name='Prediksi',

            line=dict(
                color='rgba(239,68,68,0.95)',
                width=3,
                dash='dash'
            ),

            marker=dict(
                size=6,
                color='rgba(239,68,68,1)'
            )
        ))

        # =============================================================
        # GARIS SMOOTH TREND
        # =============================================================
        fig.add_trace(go.Scatter(

            x=df_connect['Tanggal'],
            y=smooth_pred,

            mode='lines',

            name='Trend',

            line=dict(

                color='rgba(148,163,184,0.45)',

                width=2,

                shape='spline',

                smoothing=1.1
            )
        ))

        # =============================================================
        # LAYOUT
        # =============================================================
        fig.update_layout(

            template='plotly_white',

            height=520,

            hovermode='x unified',

            margin=dict(
                l=10,
                r=10,
                t=40,
                b=10
            ),

            paper_bgcolor='rgba(0,0,0,0)',

            plot_bgcolor='rgba(0,0,0,0)',

            font=dict(
                family='Arial',
                size=13,
                color='#6b7280'
            ),

            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor='rgba(0,0,0,0)'
            )
        )

        # =============================================================
        # AXIS STYLE
        # =============================================================
        fig.update_xaxes(

            showgrid=False,

            showline=False,

            zeroline=False
        )

        fig.update_yaxes(

            title='Harga',

            tickprefix='Rp ',

            showgrid=True,

            gridcolor='rgba(107,114,128,0.08)',

            zeroline=False,

            showline=False
        )

        # =============================================================
        # RENDER
        # =============================================================
        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =========================================================================
    # KOLOM KANAN -> TABEL
    # =========================================================================
    with right_col:

        st.markdown("### 📋 Hasil Prediksi")

        df_tampil_pred = df_future.copy()

        df_tampil_pred['Prediksi'] = (
            df_tampil_pred['Prediksi']
            .round(0)
            .astype(int)
        )

        st.dataframe(

            df_tampil_pred,

            use_container_width=True,

            hide_index=True,

            height=520
        )

# =============================================================================
# TAB 2 - INFORMASI MODEL (SIDE BY SIDE)
# =============================================================================
with tab2:

    # =========================================================================
    # CARD METRIK
    # =========================================================================
    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">MAE</div>
            <div class="metric-value">
                <span class="metric-unit">Rp</span>
                {mae_model:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">RMSE</div>
            <div class="metric-value">
                <span class="metric-unit">Rp</span>
                {rmse_model:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">MAPE</div>
            <div class="metric-value">
                {mape_model:.2f}
                <span class="metric-unit">%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # =========================================================================
    # LAYOUT 2 KOLOM
    # =========================================================================
    left_info, right_info = st.columns(
        [1.3, 1]
    )

    # =========================================================================
    # KOLOM KIRI -> VISUALISASI
    # =========================================================================
    with left_info:

        st.markdown(
            "### 📊 Visualisasi Evaluasi"
        )

        try:

            st.image(
                f"assets/testing_{nama_file}.png",
                use_container_width=True
            )

        except:

            st.warning(
                "Gambar evaluasi model belum tersedia."
            )

    # =========================================================================
    # KOLOM KANAN -> TABEL
    # =========================================================================
    with right_info:

        st.markdown(
            "### 📋 Hasil Evaluasi"
        )

        if not hasil_eval.empty:

            st.dataframe(

                hasil_eval,

                use_container_width=True,

                hide_index=True,

                height=520
            )

        else:

            st.info(
                "File hasil evaluasi belum tersedia."
            )

# =============================================================================
# TAB 3 - HISTORI HARGA (MODERN TRANSPARENT)
# =============================================================================
with tab3:

    st.subheader(
        f"Histori Harga {komoditas}"
    )

    # =========================================================================
    # DATA HISTORI
    # =========================================================================
    df_histori = (
        df_kom
        .reset_index()
        .sort_values('tanggal')
    )

    # =========================================================================
    # GRAFIK HISTORI MODERN
    # =========================================================================
    fig_hist = go.Figure()

    # -------------------------------------------------------------------------
    # GARIS HISTORI UTAMA
    # -------------------------------------------------------------------------
    fig_hist.add_trace(go.Scatter(

        x=df_histori['tanggal'],
        y=df_histori['harga'],

        mode='lines',

        name='Harga Historis',

        line=dict(
            color='rgba(239,68,68,0.95)',
            width=3
        ),

        hovertemplate=
        "<b>%{x}</b><br>" +
        "Harga : Rp %{y:,.0f}" +
        "<extra></extra>"
    ))

    # -------------------------------------------------------------------------
    # AREA TRANSPARAN HALUS
    # -------------------------------------------------------------------------
    fig_hist.add_trace(go.Scatter(

        x=df_histori['tanggal'],
        y=df_histori['harga'],

        mode='lines',

        line=dict(width=0),

        fill='tozeroy',

        fillcolor='rgba(239,68,68,0.10)',

        hoverinfo='skip',

        showlegend=False
    ))

    # =========================================================================
    # LAYOUT MODERN MINIMALIS
    # =========================================================================
    fig_hist.update_layout(

        template='plotly_white',

        height=600,

        hovermode='x unified',

        margin=dict(
            l=10,
            r=10,
            t=60,
            b=10
        ),

        title=dict(
            text='Grafik Histori Harga Komoditas',
            font=dict(
                size=24,
                color='#374151'
            ),
            x=0.02
        ),

        # BACKGROUND TRANSPARAN
        paper_bgcolor='rgba(0,0,0,0)',

        plot_bgcolor='rgba(0,0,0,0)',

        # FONT
        font=dict(
            family='Arial',
            size=13,
            color='#6b7280'
        ),

        # LEGEND
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,

            bgcolor='rgba(0,0,0,0)'
        )
    )

    # =========================================================================
    # CUSTOM AXIS
    # =========================================================================
    fig_hist.update_xaxes(

        title='',

        showgrid=False,

        showline=False,

        zeroline=False,

        tickfont=dict(
            size=12,
            color='#6b7280'
        ),

        rangeslider=dict(
            visible=True,
            bgcolor='rgba(239,68,68,0.04)',
            bordercolor='rgba(0,0,0,0)'
        )
    )

    fig_hist.update_yaxes(

        title='Harga',

        tickprefix='Rp ',

        showgrid=True,

        gridcolor='rgba(107,114,128,0.08)',

        gridwidth=1,

        zeroline=False,

        showline=False,

        tickfont=dict(
            size=12,
            color='#6b7280'
        )
    )

    # =========================================================================
    # RENDER CHART
    # =========================================================================
    st.plotly_chart(
        fig_hist,
        use_container_width=True
    )

    # =========================================================================
    # MINI ANALYTICS
    # =========================================================================
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:

        harga_tertinggi = df_histori['harga'].max()

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Harga Tertinggi
            </div>
            <div class="metric-value">
                <span class="metric-unit">Rp</span>
                {harga_tertinggi:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        harga_terendah = df_histori['harga'].min()

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Harga Terendah
            </div>
            <div class="metric-value">
                <span class="metric-unit">Rp</span>
                {harga_terendah:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        rata_harga = df_histori['harga'].mean()

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Rata-rata Harga
            </div>
            <div class="metric-value">
                <span class="metric-unit">Rp</span>
                {rata_harga:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # =========================================================================
    # TABEL HISTORI
    # =========================================================================
    st.subheader(
        "Tabel Data Historis"
    )

    df_tampil = (
        df_histori
        .sort_values('tanggal', ascending=False)
        .copy()
    )

    st.dataframe(

        df_tampil,

        use_container_width=True,

        hide_index=True
    )