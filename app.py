import io
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from google import genai

# =====================================================
# 1. KONFIGURASI HALAMAN & TEMA WARNA
# =====================================================

st.set_page_config(
    page_title="AI CASHFLOW PREDICTOR – Prediksi Arus Kas Daerah",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEME_PALETTES = {
    "Biru Daerah (Default)": {
        "bg": "#F4F7FB",
        "card": "#FFFFFF",
        "soft": "#EFF6FF",
        "border": "#DCE6F2",
        "primary": "#2563EB",
        "primary_dark": "#1D4ED8",
        "text": "#1E293B",
        "muted": "#64748B",
        "inflow": "#0EA5E9",
        "outflow": "#F43F5E",
        "surplus": "#10B981",
    },
    "Hijau Fiskal": {
        "bg": "#F3FAF7",
        "card": "#FFFFFF",
        "soft": "#ECFDF5",
        "border": "#D1E7DD",
        "primary": "#059669",
        "primary_dark": "#047857",
        "text": "#1E293B",
        "muted": "#64748B",
        "inflow": "#059669",
        "outflow": "#EF4444",
        "surplus": "#10B981",
    },
    "Ungu Indikator": {
        "bg": "#F7F5FC",
        "card": "#FFFFFF",
        "soft": "#F3E8FF",
        "border": "#E5DCF5",
        "primary": "#7C3AED",
        "primary_dark": "#6D28D9",
        "text": "#1E293B",
        "muted": "#64748B",
        "inflow": "#7C3AED",
        "outflow": "#F43F5E",
        "surplus": "#10B981",
    },
}

SCALE_OPTIONS: Dict[str, Tuple[float, str]] = {
    "Penuh (Satuan Asli)": (1.0, ""),
    "Ribu (Rb)": (1e3, "Rb"),
    "Juta (Jt)": (1e6, "Jt"),
    "Miliar (M)": (1e9, "M"),
    "Triliun (T)": (1e12, "T"),
}

FALLBACK_SAMPLE_DATA = [
    ("2020-01-01", 79481866352619, 25587249097941),
    ("2020-02-01", 57163592440321, 40120873105088),
    ("2020-03-01", 78879038465540, 59795759356866),
    ("2020-04-01", 81790554853733, 68292847384998),
    ("2020-05-01", 70642159715005, 91975996325255),
    ("2020-06-01", 134908557645524, 91718765002248),
    ("2020-07-01", 60669803559096, 74730420843412),
    ("2020-08-01", 114493568800835, 80132003635305),
    ("2020-09-01", 111675971760926, 89513920829208),
    ("2020-10-01", 91369519372291, 83072996815834),
    ("2020-11-01", 87400992164227, 108461246528313),
    ("2020-12-01", 147014784998373, 308555799873323),
]

# =====================================================
# 2. KONFIGURASI GEMINI API (ENV / SECRETS / OPSIONAL)
# =====================================================

load_dotenv()
MODEL_NAME = "gemini-2.5-flash"


def resolve_gemini_api_key() -> str:
    """Ambil GEMINI_API_KEY dari .env atau Streamlit Secrets jika tersedia."""
    key = os.getenv("GEMINI_API_KEY", "")
    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return key.strip()


def get_gemini_client(api_key: str) -> Optional[genai.Client]:
    """Buat client Google GenAI jika API key tersedia."""
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def inject_theme_css(palette: Dict[str, str]) -> None:
    """Terapkan tampilan kartu bersih dan minimalis sesuai tema warna."""
    st.markdown(
        f"""
        <style>
            html, body, [data-testid="stAppViewContainer"], section[data-testid="stMain"] {{
                scroll-behavior: smooth;
            }}
            .step-anchor {{
                scroll-margin-top: 4rem;
            }}
            .stApp {{
                background-color: {palette["bg"]};
                color: {palette["text"]};
            }}
            .block-container {{
                max-width: 1120px;
                padding-top: 1.8rem;
                padding-bottom: 3rem;
            }}
            .app-title {{
                font-size: 2rem;
                font-weight: 800;
                color: {palette["text"]};
                margin: 0;
                letter-spacing: -0.02em;
            }}
            .app-title span {{
                color: {palette["primary"]};
            }}
            .app-subtitle {{
                font-size: 0.98rem;
                color: {palette["muted"]};
                margin-top: 0.25rem;
                margin-bottom: 1rem;
            }}
            .flow-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.75rem;
            }}
            .flow-title {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {palette["text"]};
            }}
            .ready-badge {{
                background: #DCFCE7;
                color: #15803D;
                font-size: 0.78rem;
                font-weight: 600;
                padding: 0.22rem 0.7rem;
                border-radius: 999px;
            }}
            .node-link {{
                text-decoration: none !important;
                display: block;
                height: 100%;
            }}
            .node-box {{
                background: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 12px;
                padding: 0.85rem 1rem;
                height: 100%;
                cursor: pointer;
                transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.15s ease;
            }}
            .node-link:hover .node-box {{
                border-color: {palette["primary"]};
                background: {palette["soft"]};
                transform: translateY(-1px);
            }}
            .node-box.active {{
                background: {palette["soft"]};
                border-color: {palette["primary"]};
            }}
            .node-tag {{
                font-size: 0.72rem;
                font-weight: 700;
                color: {palette["primary"]};
                letter-spacing: 0.04em;
                margin-bottom: 0.2rem;
            }}
            .node-name {{
                font-size: 0.95rem;
                font-weight: 700;
                color: {palette["text"]};
                margin-bottom: 0.15rem;
            }}
            .node-desc {{
                font-size: 0.82rem;
                color: {palette["muted"]};
                margin: 0;
            }}
            .section-heading {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {palette["text"]};
                margin: 0 0 0.75rem 0;
            }}
            [data-testid="stVerticalBlockBorderWrapper"] {{
                background: {palette["card"]};
                border-color: {palette["border"]} !important;
                border-radius: 16px !important;
            }}
            div[data-testid="stMetric"] {{
                background: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 14px;
                padding: 0.9rem 1rem;
            }}
            .stButton > button[kind="primary"] {{
                background-color: {palette["primary"]};
                border-color: {palette["primary"]};
                border-radius: 10px;
                font-weight: 600;
            }}
            .stButton > button[kind="primary"]:hover {{
                background-color: {palette["primary_dark"]};
                border-color: {palette["primary_dark"]};
            }}
            .stDownloadButton > button {{
                border-radius: 10px;
                font-weight: 600;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 3. HELPER DATA & PERHITUNGAN ARUS KAS
# =====================================================


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Baca file Excel (.xlsx/.xls) atau CSV dengan deteksi pemisah otomatis."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = uploaded_file.getvalue()
        for sep in (",", ";", "\t"):
            try:
                frame = pd.read_csv(io.BytesIO(raw), sep=sep)
                if frame.shape[1] > 1:
                    return frame
            except Exception:
                continue
        return pd.read_csv(io.BytesIO(raw))
    return pd.read_excel(uploaded_file)


def load_sample_dataset() -> Tuple[pd.DataFrame, str]:
    """Muat dataset contoh anggaran.csv jika tersedia, atau data internal."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_path = os.path.join(base_dir, "anggaran.csv")
    if os.path.exists(sample_path):
        return pd.read_csv(sample_path), "anggaran.csv"
    return pd.DataFrame(FALLBACK_SAMPLE_DATA, columns=["Date", "Pendapatan", "Belanja"]), "Data Contoh APBD"


def to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Konversi satu atau beberapa DataFrame ke file Excel (.xlsx) di memori."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return output.getvalue()


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Konversi kolom angka secara aman termasuk format teks Rupiah/koma."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace("Rp", "", case=False, regex=False)
        .str.replace("IDR", "", case=False, regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def find_matching_column(columns: List[str], keywords: List[str]) -> Optional[str]:
    """Cari kolom yang paling cocok berdasarkan kata kunci umum."""
    lower_map = {col: col.lower().strip() for col in columns}
    for kw in keywords:
        for col, low in lower_map.items():
            if low == kw:
                return col
    for kw in keywords:
        for col, low in lower_map.items():
            if kw in low:
                return col
    return None


def auto_detect_schema(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Deteksi otomatis kolom tanggal, pendapatan/budget, belanja/actual, dan kategori."""
    cols = list(df.columns)
    date_col = find_matching_column(
        cols, ["date", "tanggal", "tgl", "periode", "bulan", "month", "waktu", "tahun"]
    )
    inflow_col = find_matching_column(
        cols,
        ["pendapatan", "penerimaan", "inflow", "kas masuk", "revenue", "income", "pad", "budget", "anggaran"],
    )
    outflow_col = find_matching_column(
        cols,
        ["belanja", "pengeluaran", "outflow", "kas keluar", "expense", "spending", "actual", "realisasi"],
    )
    cat_col = find_matching_column(
        cols, ["category", "kategori", "opd", "unit", "region", "wilayah", "daerah", "pos"]
    )

    numeric_cols = [c for c in cols if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
    if inflow_col is None and numeric_cols:
        inflow_col = numeric_cols[0]
    if outflow_col is None and len(numeric_cols) >= 2:
        outflow_col = next((c for c in numeric_cols if c != inflow_col), numeric_cols[0])

    return {"date": date_col, "inflow": inflow_col, "outflow": outflow_col, "category": cat_col}


def infer_scale_key(max_abs_value: float) -> str:
    """Tentukan skala angka terbaik berdasarkan besaran nominal data."""
    if max_abs_value >= 1e12:
        return "Triliun (T)"
    if max_abs_value >= 1e9:
        return "Miliar (M)"
    if max_abs_value >= 1e6:
        return "Juta (Jt)"
    if max_abs_value >= 1e4:
        return "Ribu (Rb)"
    return "Penuh (Satuan Asli)"


def fmt_money(value: float, divisor: float, unit_suffix: str, currency: str = "Rp") -> str:
    """Format nominal mata uang sesuai skala yang dipilih."""
    if pd.isna(value):
        return "-"
    scaled = value / divisor
    prefix = f"{currency} " if currency else ""
    suffix = f" {unit_suffix}" if unit_suffix else ""
    return f"{prefix}{scaled:,.2f}{suffix}"


def prepare_timeseries_cashflow(
    df: pd.DataFrame,
    date_col: str,
    inflow_col: str,
    outflow_col: str,
    initial_cash: float,
) -> pd.DataFrame:
    """Susun data deret waktu arus kas yang terurut kronologis."""
    work = pd.DataFrame(
        {
            "Date": pd.to_datetime(df[date_col], errors="coerce"),
            "Pendapatan": clean_numeric_series(df[inflow_col]),
            "Belanja": clean_numeric_series(df[outflow_col]),
        }
    ).dropna(subset=["Date", "Pendapatan", "Belanja"])

    if work.empty:
        return work

    agg = (
        work.groupby("Date", as_index=False)[["Pendapatan", "Belanja"]]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )
    agg["Arus_Kas_Bersih"] = agg["Pendapatan"] - agg["Belanja"]
    agg["Saldo_Kas"] = initial_cash + agg["Arus_Kas_Bersih"].cumsum()
    agg["Rasio_Belanja_Pct"] = np.where(
        agg["Pendapatan"] != 0, (agg["Belanja"] / agg["Pendapatan"]) * 100.0, np.nan
    )
    agg["Status"] = np.where(agg["Arus_Kas_Bersih"] >= 0, "Surplus", "Defisit")
    agg["Bulan"] = agg["Date"].dt.month
    return agg


def infer_future_dates(dates: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Tentukan tanggal periode berikutnya berdasarkan interval historis."""
    last_date = dates.iloc[-1]
    if len(dates) >= 2:
        median_days = dates.diff().dropna().dt.days.median()
        if 25 <= median_days <= 35:
            return pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=horizon,
                freq="MS" if last_date.day == 1 else pd.DateOffset(months=1),
            )
        if 80 <= median_days <= 100:
            return pd.date_range(start=last_date + pd.DateOffset(months=3), periods=horizon, freq=pd.DateOffset(months=3))
        if median_days >= 350:
            return pd.date_range(start=last_date + pd.DateOffset(years=1), periods=horizon, freq=pd.DateOffset(years=1))
        step = max(1, int(round(median_days)))
        return pd.date_range(start=last_date + pd.Timedelta(days=step), periods=horizon, freq=f"{step}D")
    return pd.date_range(start=last_date + pd.DateOffset(months=1), periods=horizon, freq="MS")


def forecast_values(
    values: np.ndarray,
    hist_months: np.ndarray,
    future_months: np.ndarray,
    horizon: int,
    method: str,
) -> np.ndarray:
    """Hitung proyeksi deret angka sesuai metode yang dipilih."""
    n = len(values)
    if n < 2:
        const = float(values[-1]) if n == 1 else 0.0
        return np.full(horizon, const)

    t = np.arange(n, dtype=float)
    future_t = np.arange(n, n + horizon, dtype=float)
    slope, intercept = np.polyfit(t, values, 1)
    linear_hist = slope * t + intercept
    linear_future = slope * future_t + intercept

    if method == "Regresi Linear":
        preds = linear_future
    elif method == "Moving Average":
        win = min(6, n)
        preds = np.full(horizon, float(np.mean(values[-win:])))
    else:
        if np.all(linear_hist > 0) and np.all(values >= 0):
            ratios = values / np.maximum(linear_hist, 1e-9)
            factors = {
                m: float(np.mean(ratios[hist_months == m])) if np.any(hist_months == m) else 1.0
                for m in range(1, 13)
            }
            avg_factor = float(np.mean(list(factors.values()))) or 1.0
            preds = np.array(
                [linear_future[i] * (factors.get(int(future_months[i]), 1.0) / avg_factor) for i in range(horizon)]
            )
        else:
            diffs = values - linear_hist
            offsets = {
                m: float(np.mean(diffs[hist_months == m])) if np.any(hist_months == m) else 0.0
                for m in range(1, 13)
            }
            preds = np.array([linear_future[i] + offsets.get(int(future_months[i]), 0.0) for i in range(horizon)])

    return np.maximum(preds, 0.0)


def build_cashflow_forecast(
    hist_df: pd.DataFrame,
    horizon: int,
    method: str,
    rev_adj_pct: float,
    exp_adj_pct: float,
    min_reserve: float,
) -> pd.DataFrame:
    """Bangun tabel prediksi arus kas dan kebutuhan cadangan kas daerah."""
    future_dates = infer_future_dates(hist_df["Date"], horizon)
    hist_months = hist_df["Bulan"].to_numpy()
    future_months = future_dates.month.to_numpy()

    rev_base = forecast_values(hist_df["Pendapatan"].to_numpy(dtype=float), hist_months, future_months, horizon, method)
    exp_base = forecast_values(hist_df["Belanja"].to_numpy(dtype=float), hist_months, future_months, horizon, method)

    rev_sim = rev_base * (1.0 + rev_adj_pct / 100.0)
    exp_sim = exp_base * (1.0 + exp_adj_pct / 100.0)
    net_sim = rev_sim - exp_sim

    last_cash = float(hist_df["Saldo_Kas"].iloc[-1])
    saldo_sim = last_cash + np.cumsum(net_sim)
    shortfall = np.maximum(min_reserve - saldo_sim, 0.0)

    return pd.DataFrame(
        {
            "Date": future_dates,
            "Pendapatan": rev_sim,
            "Belanja": exp_sim,
            "Arus_Kas_Bersih": net_sim,
            "Saldo_Kas": saldo_sim,
            "Kebutuhan_Tambahan_Kas": shortfall,
            "Status": np.where(net_sim >= 0, "Proyeksi Surplus", "Proyeksi Defisit"),
        }
    )


def build_rule_based_summary(
    ts_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    divisor: float,
    unit_suffix: str,
    currency: str,
    is_english: bool,
) -> str:
    """Buat ringkasan analisis otomatis tanpa memerlukan API Key eksternal."""
    tot_in = float(ts_df["Pendapatan"].sum())
    tot_out = float(ts_df["Belanja"].sum())
    tot_net = float(ts_df["Arus_Kas_Bersih"].sum())
    pred_in = float(forecast_df["Pendapatan"].sum())
    pred_out = float(forecast_df["Belanja"].sum())
    pred_net = float(forecast_df["Arus_Kas_Bersih"].sum())

    deficit_fc = forecast_df[forecast_df["Arus_Kas_Bersih"] < 0]
    worst_hist = ts_df.loc[ts_df["Arus_Kas_Bersih"].idxmin()]
    best_hist = ts_df.loc[ts_df["Arus_Kas_Bersih"].idxmax()]
    worst_fc = forecast_df.loc[forecast_df["Arus_Kas_Bersih"].idxmin()]
    total_deficit_need = float(abs(deficit_fc["Arus_Kas_Bersih"].sum()))
    peak_shortfall = float(forecast_df["Kebutuhan_Tambahan_Kas"].max())

    if is_english:
        return (
            f"### Automated Regional Cashflow Summary\n"
            f"- **Historical Performance ({len(ts_df)} periods):** Total revenue reached **{fmt_money(tot_in, divisor, unit_suffix, currency)}**, "
            f"total spending was **{fmt_money(tot_out, divisor, unit_suffix, currency)}**, resulting in a net cashflow of **{fmt_money(tot_net, divisor, unit_suffix, currency)}**.\n"
            f"- **Historical Peak & Low:** Highest surplus occurred in **{best_hist['Date'].strftime('%b %Y')}** "
            f"({fmt_money(float(best_hist['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}), while the largest deficit was in **{worst_hist['Date'].strftime('%b %Y')}** "
            f"({fmt_money(float(worst_hist['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}).\n"
            f"- **Forecast Horizon ({len(forecast_df)} periods):** Projected revenue is **{fmt_money(pred_in, divisor, unit_suffix, currency)}** against projected spending of "
            f"**{fmt_money(pred_out, divisor, unit_suffix, currency)}** (net **{fmt_money(pred_net, divisor, unit_suffix, currency)}**).\n"
            f"- **Liquidity & Financing Needs:** **{len(deficit_fc)}** upcoming periods show projected deficits, peaking in **{worst_fc['Date'].strftime('%b %Y')}** "
            f"({fmt_money(float(worst_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}). Estimated financing/reserve need is **{fmt_money(max(total_deficit_need, peak_shortfall), divisor, unit_suffix, currency)}**."
        )

    return (
        f"### Ringkasan Analisis Arus Kas Daerah\n"
        f"- **Kinerja Historis ({len(ts_df)} periode):** Total pendapatan tercatat **{fmt_money(tot_in, divisor, unit_suffix, currency)}** "
        f"dengan total belanja **{fmt_money(tot_out, divisor, unit_suffix, currency)}**, menghasilkan arus kas bersih **{fmt_money(tot_net, divisor, unit_suffix, currency)}**.\n"
        f"- **Pola Surplus & Defisit Tertinggi:** Surplus tertinggi terjadi pada **{best_hist['Date'].strftime('%b %Y')}** "
        f"({fmt_money(float(best_hist['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}), sedangkan defisit terbesar terjadi pada **{worst_hist['Date'].strftime('%b %Y')}** "
        f"({fmt_money(float(worst_hist['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}).\n"
        f"- **Proyeksi {len(forecast_df)} Periode Mendatang:** Estimasi pendapatan sebesar **{fmt_money(pred_in, divisor, unit_suffix, currency)}** "
        f"dan belanja sebesar **{fmt_money(pred_out, divisor, unit_suffix, currency)}** (arus kas bersih **{fmt_money(pred_net, divisor, unit_suffix, currency)}**).\n"
        f"- **Kebutuhan Keuangan & Likuiditas:** Terdapat **{len(deficit_fc)} periode** rawan defisit dengan tekanan terbesar pada **{worst_fc['Date'].strftime('%b %Y')}** "
        f"({fmt_money(float(worst_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}). Kebutuhan cadangan kas / pembiayaan yang perlu disiapkan diperkirakan sekitar **{fmt_money(max(total_deficit_need, peak_shortfall), divisor, unit_suffix, currency)}**."
    )


def answer_question_offline(
    question: str,
    ts_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    divisor: float,
    unit_suffix: str,
    currency: str,
) -> str:
    """Jawab pertanyaan umum tentang data secara lokal jika API Key Gemini belum diisi."""
    q = question.lower()
    deficit_fc = forecast_df[forecast_df["Arus_Kas_Bersih"] < 0]
    worst_fc = forecast_df.loc[forecast_df["Arus_Kas_Bersih"].idxmin()]
    best_fc = forecast_df.loc[forecast_df["Arus_Kas_Bersih"].idxmax()]
    total_deficit_need = float(abs(deficit_fc["Arus_Kas_Bersih"].sum()))
    peak_shortfall = float(forecast_df["Kebutuhan_Tambahan_Kas"].max())

    if any(w in q for w in ["defisit", "rawan", "kritis", "kurang", "minus"]):
        if deficit_fc.empty:
            return "Berdasarkan skenario prediksi saat ini, tidak ada periode yang mengalami defisit arus kas bersih."
        daftar = ", ".join(deficit_fc["Date"].dt.strftime("%b %Y").tolist())
        return (
            f"Periode proyeksi yang mengalami defisit adalah: **{daftar}**.\n\n"
            f"Defisit terbesar diperkirakan terjadi pada **{worst_fc['Date'].strftime('%b %Y')}** sebesar "
            f"**{fmt_money(float(worst_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
        )
    if any(w in q for w in ["cadangan", "kebutuhan", "pembiayaan", "dana", "saldo"]):
        return (
            f"Estimasi total akumulasi defisit selama horizon prediksi adalah **{fmt_money(total_deficit_need, divisor, unit_suffix, currency)}**, "
            f"dan puncak kebutuhan tambahan kas terhadap batas cadangan minimum adalah **{fmt_money(peak_shortfall, divisor, unit_suffix, currency)}**."
        )
    if any(w in q for w in ["surplus", "tertinggi", "terbaik", "naik"]):
        return (
            f"Surplus proyeksi tertinggi diperkirakan terjadi pada **{best_fc['Date'].strftime('%b %Y')}** sebesar "
            f"**{fmt_money(float(best_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
        )
    return build_rule_based_summary(ts_df, forecast_df, divisor, unit_suffix, currency, False)


# =====================================================
# 4. HEADER & PENGATURAN RINGKAS
# =====================================================

with st.sidebar:
    st.subheader("Pengaturan Tampilan & AI")
    theme_name = st.selectbox("Tema Warna:", list(THEME_PALETTES.keys()), index=0)
    currency_symbol = st.text_input("Simbol Mata Uang:", value="Rp")
    env_api_key = resolve_gemini_api_key()
    manual_api_key = st.text_input(
        "Gemini API Key (Opsional)",
        value="",
        type="password",
        placeholder="Kosongkan jika pakai mode standar",
        help="Jika diisi (atau ada di .env / Streamlit Secrets), analisis AI memakai Google Gemini.",
    )
    active_api_key = manual_api_key.strip() or env_api_key

palette = THEME_PALETTES[theme_name]
inject_theme_css(palette)

st.markdown(
    """
    <h1 class="app-title">AI CASHFLOW <span>PREDICTOR</span></h1>
    <p class="app-subtitle">AI Prediksi Arus Kas dan Kebutuhan Keuangan Daerah</p>
    """,
    unsafe_allow_html=True,
)

top_c1, top_c2, top_c3 = st.columns([1.2, 1.3, 1.5])
with top_c1:
    language = st.selectbox("Bahasa", ["Bahasa Indonesia", "English"], label_visibility="collapsed")
with top_c2:
    theme_name_inline = st.selectbox(
        "Warna Tema",
        list(THEME_PALETTES.keys()),
        index=list(THEME_PALETTES.keys()).index(theme_name),
        label_visibility="collapsed",
        key="inline_theme",
    )
    if theme_name_inline != theme_name:
        palette = THEME_PALETTES[theme_name_inline]
        inject_theme_css(palette)

is_en = language == "English"
top_export_slot = top_c3.empty()

# =====================================================
# 5. KARTU ALUR ANALISIS (4 LANGKAH BERSIH)
# =====================================================

with st.container(border=True):
    st.markdown(
        f"""
        <div class="flow-header">
            <div class="flow-title">{"Cashflow Analysis Flow" if is_en else "Alur Analisis Arus Kas"}</div>
            <div class="ready-badge">{"Ready" if is_en else "Siap"}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n1, n2, n3, n4 = st.columns(4)
    nodes = [
        ("langkah-1", "LANGKAH 01", "Input Data", "Pilih sumber dan unggah file", True),
        ("langkah-2", "LANGKAH 02", "Mesin Prediksi", "Atur metode, horizon & simulasi", False),
        ("langkah-3", "LANGKAH 03", "Visualisasi", "Grafik tren, saldo & proyeksi", False),
        ("langkah-4", "LANGKAH 04", "Ringkasan & Laporan", "Analisis, tanya jawab & ekspor", False),
    ]
    if is_en:
        nodes = [
            ("langkah-1", "STEP 01", "Data Input", "Select source and upload file", True),
            ("langkah-2", "STEP 02", "Forecast Engine", "Set method, horizon & scenario", False),
            ("langkah-3", "STEP 03", "Visualization", "Trend, cash balance & forecast", False),
            ("langkah-4", "STEP 04", "Summary & Report", "Insights, Q&A and export", False),
        ]

    for col, (anchor_id, tag, title, desc, is_active) in zip([n1, n2, n3, n4], nodes):
        cls = "node-box active" if is_active else "node-box"
        col.markdown(
            f"""
            <a href="#{anchor_id}" class="node-link">
                <div class="{cls}">
                    <div class="node-tag">{tag}</div>
                    <div class="node-name">{title}</div>
                    <p class="node-desc">{desc}</p>
                </div>
            </a>
            """,
            unsafe_allow_html=True,
        )

# =====================================================
# 6. BAGIAN 1: PILIH JENIS ANALISIS & SUMBER DATA
# =====================================================

st.markdown('<div id="langkah-1" class="step-anchor"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.markdown(
        f'<p class="section-heading">1. {"Select data source & analysis mode" if is_en else "Pilih jenis analisis & sumber data"}</p>',
        unsafe_allow_html=True,
    )

    s_col1, s_col2 = st.columns([1.4, 1.6])
    with s_col1:
        source_mode = st.radio(
            "Sumber Data:",
            [
                "Gunakan Data Contoh Daerah (anggaran.csv)",
                "Unggah File Sendiri (Excel / CSV)",
            ],
            horizontal=False,
        )
        sample_df_preview, _ = load_sample_dataset()
        st.download_button(
            label="Unduh Template Excel Contoh (.xlsx)",
            data=to_excel_bytes({"Data_Arus_Kas": sample_df_preview}),
            file_name="template_arus_kas_daerah.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    raw_df: Optional[pd.DataFrame] = None
    dataset_label = ""
    with s_col2:
        if source_mode == "Unggah File Sendiri (Excel / CSV)":
            uploaded_file = st.file_uploader(
                "Unggah dataset keuangan (.xlsx, .xls, .csv)",
                type=["xlsx", "xls", "csv"],
            )
            if uploaded_file is not None:
                try:
                    raw_df = load_uploaded_file(uploaded_file)
                    dataset_label = uploaded_file.name
                except Exception as exc:
                    st.error(f"Gagal membaca file: {exc}")
                    st.stop()
            else:
                st.info("Silakan unggah file Excel/CSV atau pilih data contoh di sebelah kiri.")
                st.stop()
        else:
            raw_df, dataset_label = load_sample_dataset()
            st.success(f"Menggunakan dataset aktif: **{dataset_label}** ({len(raw_df)} baris)")

if raw_df is None or raw_df.empty:
    st.error("Dataset kosong atau tidak dapat diproses.")
    st.stop()

detected = auto_detect_schema(raw_df)
all_cols = list(raw_df.columns)
date_choices = ["(Tidak ada / Mode Kategori)"] + all_cols
cat_choices = ["(Tidak ada)"] + all_cols

with st.expander("Sesuaikan Mapping Kolom & Skala Satuan (Fleksibel)", expanded=False):
    m1, m2, m3, m4, m5 = st.columns(5)
    default_date_idx = date_choices.index(detected["date"]) if detected["date"] in date_choices else 0
    date_col_sel = m1.selectbox("Kolom Tanggal / Periode", date_choices, index=default_date_idx)
    date_col = None if date_col_sel == "(Tidak ada / Mode Kategori)" else date_col_sel

    inflow_idx = all_cols.index(detected["inflow"]) if detected["inflow"] in all_cols else 0
    inflow_col = m2.selectbox("Kas Masuk / Pendapatan / Budget", all_cols, index=inflow_idx)

    outflow_idx = (
        all_cols.index(detected["outflow"])
        if detected["outflow"] in all_cols
        else min(1, len(all_cols) - 1)
    )
    outflow_col = m3.selectbox("Kas Keluar / Belanja / Actual", all_cols, index=outflow_idx)

    default_cat_idx = cat_choices.index(detected["category"]) if detected["category"] in cat_choices else 0
    cat_col_sel = m4.selectbox("Kategori / Wilayah (Opsional)", cat_choices, index=default_cat_idx)
    cat_col = None if cat_col_sel == "(Tidak ada)" else cat_col_sel

    sample_max = float(
        max(
            clean_numeric_series(raw_df[inflow_col]).abs().max(skipna=True) or 0,
            clean_numeric_series(raw_df[outflow_col]).abs().max(skipna=True) or 0,
        )
    )
    scale_keys = list(SCALE_OPTIONS.keys())
    scale_key = m5.selectbox(
        "Skala Angka",
        scale_keys,
        index=scale_keys.index(infer_scale_key(sample_max)),
    )
    divisor, unit_suffix = SCALE_OPTIONS[scale_key]

filtered_df = raw_df.copy()
if cat_col is not None and date_col is not None:
    cats = ["Semua"] + sorted(filtered_df[cat_col].dropna().astype(str).unique().tolist())
    chosen_cat = st.selectbox(f"Filter {cat_col}:", cats)
    if chosen_cat != "Semua":
        filtered_df = filtered_df[filtered_df[cat_col].astype(str) == chosen_cat]

# =====================================================
# 7. MODE TIME-SERIES ARUS KAS & PREDIKSI DAERAH
# =====================================================

if date_col is not None:
    st.markdown('<div id="langkah-2" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">2. {"Prediction & Regional Fiscal Simulation" if is_en else "Pengaturan Prediksi & Simulasi Kebutuhan Kas"}</p>',
            unsafe_allow_html=True,
        )
        p1, p2, p3 = st.columns(3)
        horizon = p1.slider("Horizon Prediksi (Periode ke depan)", min_value=3, max_value=24, value=12, step=1)
        forecast_method = p2.selectbox(
            "Metode Prediksi",
            ["Trend + Musiman", "Moving Average", "Regresi Linear"],
        )
        rev_adj_pct = p3.slider("Simulasi Pertumbuhan Pendapatan (%)", -30, 30, 0, step=1)

        p4, p5, p6 = st.columns(3)
        exp_adj_pct = p4.slider("Simulasi Perubahan Belanja (%)", -30, 30, 0, step=1)
        initial_cash_scaled = p5.number_input(
            f"Saldo Kas Awal Daerah ({unit_suffix or 'Satuan Asli'})",
            min_value=0.0,
            value=0.0,
            step=10.0,
        )
        min_reserve_scaled = p6.number_input(
            f"Target Cadangan Kas Minimum ({unit_suffix or 'Satuan Asli'})",
            min_value=0.0,
            value=0.0,
            step=10.0,
        )
        initial_cash = initial_cash_scaled * divisor
        min_reserve = min_reserve_scaled * divisor

    ts_df = prepare_timeseries_cashflow(filtered_df, date_col, inflow_col, outflow_col, initial_cash)
    if ts_df.empty:
        st.error("Data tanggal atau angka tidak valid. Silakan periksa mapping kolom.")
        st.stop()

    forecast_df = build_cashflow_forecast(ts_df, horizon, forecast_method, rev_adj_pct, exp_adj_pct, min_reserve)

    total_pendapatan = float(ts_df["Pendapatan"].sum())
    total_belanja = float(ts_df["Belanja"].sum())
    total_net = float(ts_df["Arus_Kas_Bersih"].sum())
    pred_net = float(forecast_df["Arus_Kas_Bersih"].sum())
    deficit_periods = forecast_df[forecast_df["Arus_Kas_Bersih"] < 0]
    total_deficit_need = float(abs(deficit_periods["Arus_Kas_Bersih"].sum()))
    peak_reserve_need = float(forecast_df["Kebutuhan_Tambahan_Kas"].max())
    need_amount = max(total_deficit_need, peak_reserve_need)

    export_bytes = to_excel_bytes(
        {
            "Historis": ts_df.assign(Date=ts_df["Date"].dt.strftime("%Y-%m-%d")),
            "Prediksi_Arus_Kas": forecast_df.assign(Date=forecast_df["Date"].dt.strftime("%Y-%m-%d")),
        }
    )
    top_export_slot.download_button(
        label="Pilih & Unduh Laporan (.xlsx)",
        data=export_bytes,
        file_name="laporan_prediksi_arus_kas.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pendapatan Historis", fmt_money(total_pendapatan, divisor, unit_suffix, currency_symbol))
    k2.metric("Total Belanja Historis", fmt_money(total_belanja, divisor, unit_suffix, currency_symbol))
    k3.metric(
        "Arus Kas Bersih Historis",
        fmt_money(total_net, divisor, unit_suffix, currency_symbol),
        delta=f"Proyeksi {horizon} prd: {fmt_money(pred_net, divisor, unit_suffix, currency_symbol)}",
    )
    k4.metric(
        "Estimasi Kebutuhan Dana / Defisit",
        fmt_money(need_amount, divisor, unit_suffix, currency_symbol),
        delta=f"{len(deficit_periods)} periode defisit",
        delta_color="inverse" if len(deficit_periods) > 0 else "normal",
    )

    st.markdown('<div id="langkah-3" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">3. {"Cashflow Visualization & Forecast" if is_en else "Visualisasi Arus Kas & Hasil Prediksi"}</p>',
            unsafe_allow_html=True,
        )

        tab_v1, tab_v2, tab_v3 = st.tabs(
            [
                "Tren Historis & Prediksi",
                "Surplus / Defisit & Saldo Kas",
                "Tabel Data & Proyeksi",
            ]
        )

        with tab_v1:
            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=ts_df["Date"],
                    y=ts_df["Pendapatan"] / divisor,
                    mode="lines",
                    name=f"{inflow_col} (Historis)",
                    line=dict(color=palette["inflow"], width=2.2),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=ts_df["Date"],
                    y=ts_df["Belanja"] / divisor,
                    mode="lines",
                    name=f"{outflow_col} (Historis)",
                    line=dict(color=palette["outflow"], width=2.2),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["Date"],
                    y=forecast_df["Pendapatan"] / divisor,
                    mode="lines+markers",
                    name=f"{inflow_col} (Prediksi)",
                    line=dict(color=palette["inflow"], width=2.8, dash="dash"),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["Date"],
                    y=forecast_df["Belanja"] / divisor,
                    mode="lines+markers",
                    name=f"{outflow_col} (Prediksi)",
                    line=dict(color=palette["outflow"], width=2.8, dash="dash"),
                )
            )
            fig_fc.update_layout(
                title=f"Historis vs Prediksi {inflow_col} & {outflow_col} ({unit_suffix or currency_symbol})",
                plot_bgcolor="white",
                paper_bgcolor="white",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_fc, width="stretch")

        with tab_v2:
            c_left, c_right = st.columns(2)
            with c_left:
                fc_plot = forecast_df.copy()
                fc_plot["Net_Disp"] = fc_plot["Arus_Kas_Bersih"] / divisor
                fig_bar = px.bar(
                    fc_plot,
                    x="Date",
                    y="Net_Disp",
                    color="Status",
                    color_discrete_map={
                        "Proyeksi Surplus": palette["surplus"],
                        "Proyeksi Defisit": palette["outflow"],
                    },
                    title="Proyeksi Surplus / Defisit per Periode",
                    labels={"Net_Disp": f"Arus Kas Bersih ({unit_suffix})", "Date": "Periode"},
                )
                fig_bar.update_layout(plot_bgcolor="white", paper_bgcolor="white")
                fig_bar.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
                st.plotly_chart(fig_bar, width="stretch")

            with c_right:
                fig_cash = go.Figure()
                fig_cash.add_trace(
                    go.Scatter(
                        x=forecast_df["Date"],
                        y=forecast_df["Saldo_Kas"] / divisor,
                        mode="lines+markers",
                        fill="tozeroy",
                        name="Proyeksi Saldo Kas",
                        line=dict(color=palette["primary"], width=2.5),
                    )
                )
                if min_reserve > 0:
                    fig_cash.add_hline(
                        y=min_reserve / divisor,
                        line_dash="dot",
                        line_color="#F59E0B",
                        annotation_text="Cadangan Kas Minimum",
                    )
                fig_cash.update_layout(
                    title="Proyeksi Posisi Saldo Kas Daerah",
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    hovermode="x unified",
                )
                st.plotly_chart(fig_cash, width="stretch")

        with tab_v3:
            fc_disp = forecast_df.copy()
            for col in ["Pendapatan", "Belanja", "Arus_Kas_Bersih", "Saldo_Kas", "Kebutuhan_Tambahan_Kas"]:
                fc_disp[col] = fc_disp[col] / divisor
            fc_disp["Date"] = fc_disp["Date"].dt.strftime("%Y-%m-%d")
            st.dataframe(
                fc_disp.style.format(
                    {
                        "Pendapatan": "{:,.2f}",
                        "Belanja": "{:,.2f}",
                        "Arus_Kas_Bersih": "{:,.2f}",
                        "Saldo_Kas": "{:,.2f}",
                        "Kebutuhan_Tambahan_Kas": "{:,.2f}",
                    }
                ),
                width="stretch",
            )

    st.markdown('<div id="langkah-4" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">4. {"Summary, Q&A & Report" if is_en else "Ringkasan Analisis, Tanya Data & Laporan"}</p>',
            unsafe_allow_html=True,
        )

        st.markdown(build_rule_based_summary(ts_df, forecast_df, divisor, unit_suffix, currency_symbol, is_en))

        col_btn1, _ = st.columns([1.4, 2.6])
        if col_btn1.button("Buat Analisis Mendalam (Gemini AI)", type="primary"):
            client = get_gemini_client(active_api_key)
            if not client:
                st.info(
                    "Ringkasan otomatis di atas sudah siap digunakan. Jika ingin memakai analisis AI dari Google Gemini, "
                    "masukkan `GEMINI_API_KEY` di `.env`, Streamlit Secrets, atau panel samping."
                )
            else:
                with st.spinner("Menyusun analisis dengan Gemini..."):
                    fc_summary = forecast_df.assign(Date=forecast_df["Date"].dt.strftime("%Y-%m")).to_string(index=False)
                    prompt = f"""
Anda adalah analis keuangan daerah (APBD & Treasury).
Analisis data historis ringkas dan hasil prediksi arus kas berikut (dalam satuan asli, skala tampilan {scale_key}):

Ringkasan Historis:
- Total Pendapatan: {total_pendapatan:,.2f}
- Total Belanja: {total_belanja:,.2f}
- Arus Kas Bersih: {total_net:,.2f}

Tabel Proyeksi ({forecast_method}, {horizon} periode):
{fc_summary}

Buat analisis terstruktur dalam {'English' if is_en else 'Bahasa Indonesia'}:
1. Ringkasan Kondisi Arus Kas
2. Periode Rawan Defisit & Lonjakan Belanja
3. Estimasi Kebutuhan Keuangan / Pembiayaan Daerah
4. Rekomendasi Pengelolaan Kas
Jangan mengarang angka di luar data yang diberikan.
"""
                    try:
                        resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
                        st.session_state["gemini_report"] = resp.text
                    except Exception as exc:
                        st.error(f"Gemini API Error: {exc}")

        if st.session_state.get("gemini_report"):
            st.markdown(st.session_state["gemini_report"])

        st.divider()
        st.markdown("**Tanya Jawab Data Arus Kas**")
        if "qa_history" not in st.session_state:
            st.session_state["qa_history"] = []

        for msg in st.session_state["qa_history"]:
            st.chat_message(msg["role"]).markdown(msg["content"])

        user_q = st.chat_input("Contoh: Bulan apa yang paling rawan defisit? / Berapa cadangan kas ideal?")
        if user_q:
            st.session_state["qa_history"].append({"role": "user", "content": user_q})
            st.chat_message("user").markdown(user_q)

            client = get_gemini_client(active_api_key)
            if client:
                with st.spinner("Menyiapkan jawaban..."):
                    try:
                        fc_txt = forecast_df.assign(Date=forecast_df["Date"].dt.strftime("%Y-%m")).to_string(index=False)
                        q_prompt = (
                            f"Jawab pertanyaan berikut berdasarkan data prediksi arus kas daerah ini:\n"
                            f"{fc_txt}\n\nPertanyaan: {user_q}\nJawab singkat, jelas, dalam {language}."
                        )
                        ans = client.models.generate_content(model=MODEL_NAME, contents=q_prompt).text
                    except Exception as exc:
                        ans = f"Gagal memanggil Gemini API ({exc}).\n\n" + answer_question_offline(
                            user_q, ts_df, forecast_df, divisor, unit_suffix, currency_symbol
                        )
            else:
                ans = answer_question_offline(user_q, ts_df, forecast_df, divisor, unit_suffix, currency_symbol)

            st.session_state["qa_history"].append({"role": "assistant", "content": ans})
            st.chat_message("assistant").markdown(ans)

# =====================================================
# 8. MODE KATEGORI (FALLBACK BUDGET VS ACTUALS)
# =====================================================
else:
    cat_label = cat_col if cat_col else all_cols[0]
    work_df = pd.DataFrame(
        {
            "Category": filtered_df[cat_label].astype(str),
            "Budget": clean_numeric_series(filtered_df[inflow_col]),
            "Actual": clean_numeric_series(filtered_df[outflow_col]),
        }
    ).dropna(subset=["Budget", "Actual"])

    if work_df.empty:
        st.error("Kolom numerik tidak valid atau kosong.")
        st.stop()

    work_df["Variance"] = work_df["Actual"] - work_df["Budget"]
    work_df["Variance %"] = (work_df["Variance"] / work_df["Budget"].replace(0, np.nan)) * 100.0

    total_budget = float(work_df["Budget"].sum())
    total_actual = float(work_df["Actual"].sum())
    total_variance = total_actual - total_budget

    top_export_slot.download_button(
        label="Pilih & Unduh Laporan (.xlsx)",
        data=to_excel_bytes({"Analisis_Kategori": work_df}),
        file_name="laporan_budget_actuals.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )

    st.markdown('<div id="langkah-2" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<p class="section-heading">2. Simulasi Kebutuhan Anggaran (Mode Kategori)</p>', unsafe_allow_html=True)
        adj_cat_pct = st.slider("Proyeksi Penyesuaian Anggaran Periode Berikutnya (%)", -30, 30, 5, step=1)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Total {inflow_col}", fmt_money(total_budget, divisor, unit_suffix, currency_symbol))
    c2.metric(f"Total {outflow_col}", fmt_money(total_actual, divisor, unit_suffix, currency_symbol))
    c3.metric("Total Variance", fmt_money(total_variance, divisor, unit_suffix, currency_symbol))

    st.markdown('<div id="langkah-3" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<p class="section-heading">3. Visualisasi Variance per Kategori</p>', unsafe_allow_html=True)
        disp_cat = work_df.copy()
        disp_cat["Proyeksi_Kebutuhan"] = disp_cat["Actual"] * (1.0 + adj_cat_pct / 100.0)
        for col in ["Budget", "Actual", "Variance", "Proyeksi_Kebutuhan"]:
            disp_cat[col] = disp_cat[col] / divisor
        st.dataframe(disp_cat, width="stretch")

        fig_bar = px.bar(
            disp_cat,
            x="Category",
            y="Variance",
            color="Variance",
            title=f"Variance per {cat_label}",
            text_auto=".2s",
            color_continuous_scale=[palette["surplus"], "#FACC15", palette["outflow"]],
        )
        fig_bar.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_bar, width="stretch")

    st.markdown('<div id="langkah-4" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<p class="section-heading">4. Ringkasan & Tanya Data</p>', unsafe_allow_html=True)
        st.markdown(
            f"- Total **{inflow_col}**: **{fmt_money(total_budget, divisor, unit_suffix, currency_symbol)}**\n"
            f"- Total **{outflow_col}**: **{fmt_money(total_actual, divisor, unit_suffix, currency_symbol)}**\n"
            f"- Selisih (**Variance**): **{fmt_money(total_variance, divisor, unit_suffix, currency_symbol)}**"
        )
        if st.button("Buat Analisis Gemini AI", type="primary"):
            client = get_gemini_client(active_api_key)
            if not client:
                st.info("Masukkan `GEMINI_API_KEY` di `.env` atau sidebar jika ingin mengaktifkan analisis Gemini.")
            else:
                with st.spinner("Gemini sedang menganalisis..."):
                    try:
                        prompt = f"Analisis data Budget vs Actual berikut dalam {language}:\n{work_df.to_string(index=False)}"
                        resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
                        st.markdown(resp.text)
                    except Exception as exc:
                        st.error(f"Gemini API Error: {exc}")
