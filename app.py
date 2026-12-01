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
# 1. KONFIGURASI HALAMAN & TEMA (TERANG / GELAP)
# =====================================================

st.set_page_config(
    page_title="AI CASHFLOW PREDICTOR – Prediksi Arus Kas Daerah",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISPLAY_MODES = {
    "light": {
        "is_dark": False,
        "label_id": "Mode Terang (Biru - Putih)",
        "label_en": "Light Mode (Blue - White)",
        "bg": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "card": "#FFFFFF",
        "header_bg": "linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%)",
        "header_border": "#BFDBFE",
        "soft": "#EFF6FF",
        "border": "#E2E8F0",
        "primary": "#1D4ED8",
        "primary_light": "#2563EB",
        "primary_dark": "#1E40AF",
        "text": "#0F172A",
        "muted": "#334155",
        "input_bg": "#FFFFFF",
        "input_border": "#CBD5E1",
        "badge_bg": "#DBEAFE",
        "badge_text": "#1E40AF",
        "ready_bg": "#DCFCE7",
        "ready_text": "#15803D",
        "chart_bg": "#FFFFFF",
        "chart_grid": "#E2E8F0",
        "chart_line": "#CBD5E1",
        "inflow": "#2563EB",
        "outflow": "#EF4444",
        "surplus": "#10B981",
    },
    "dark": {
        "is_dark": True,
        "label_id": "Mode Gelap (Biru - Hitam)",
        "label_en": "Dark Mode (Blue - Black)",
        "bg": "#060911",
        "sidebar_bg": "#0B111E",
        "card": "#0F1624",
        "header_bg": "linear-gradient(135deg, #090E1A 0%, #0F234B 100%)",
        "header_border": "#1E3A8A",
        "soft": "rgba(37, 99, 235, 0.20)",
        "border": "#1E293B",
        "primary": "#3B82F6",
        "primary_light": "#60A5FA",
        "primary_dark": "#2563EB",
        "text": "#FFFFFF",
        "muted": "#CBD5E1",
        "input_bg": "#111A2E",
        "input_border": "#334155",
        "badge_bg": "rgba(59, 130, 246, 0.24)",
        "badge_text": "#BFDBFE",
        "ready_bg": "rgba(16, 185, 129, 0.20)",
        "ready_text": "#6EE7B7",
        "chart_bg": "#0F1624",
        "chart_grid": "#1E293B",
        "chart_line": "#334155",
        "inflow": "#60A5FA",
        "outflow": "#F87171",
        "surplus": "#34D399",
    },
}

SCALE_OPTIONS: Dict[str, Tuple[float, str, str, str]] = {
    "full": (1.0, "", "Penuh (Satuan Asli)", "Full (Original)"),
    "k": (1e3, "Rb", "Ribu (Rb)", "Thousand (K)"),
    "m": (1e6, "Jt", "Juta (Jt)", "Million (M)"),
    "b": (1e9, "M", "Miliar (M)", "Billion (B)"),
    "t": (1e12, "T", "Triliun (T)", "Trillion (T)"),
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


def tr(id_text: str, en_text: str, is_en: bool) -> str:
    """Kembalikan teks sesuai bahasa UI aktif."""
    return en_text if is_en else id_text


def inject_theme_css(palette: Dict[str, object]) -> None:
    """Terapkan CSS profesional untuk Mode Terang (Biru-Putih) dan Mode Gelap (Biru-Hitam)."""
    st.markdown(
        f"""
        <style>
            html, body, [data-testid="stAppViewContainer"], section[data-testid="stMain"] {{
                scroll-behavior: smooth;
                accent-color: {palette["primary"]};
            }}
            .step-anchor {{
                scroll-margin-top: 4rem;
            }}
            header[data-testid="stHeader"] {{
                background: transparent !important;
            }}
            .stApp {{
                background-color: {palette["bg"]} !important;
                color: {palette["text"]} !important;
            }}
            [data-testid="stSidebar"] {{
                background-color: {palette["sidebar_bg"]} !important;
                border-right: 1px solid {palette["border"]} !important;
            }}
            .block-container {{
                max-width: 1140px;
                padding-top: 1.6rem;
                padding-bottom: 3rem;
            }}
            .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp small,
            .stApp div, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
            [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] label, [data-testid="stSidebar"] div,
            [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
            [data-testid="stSlider"] p, [data-testid="stSlider"] span,
            [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
            [data-testid="stThumbValue"], [data-testid="stRadio"] label,
            [data-testid="stRadio"] p, [data-testid="stCaptionContainer"],
            [data-testid="stMarkdownContainer"] {{
                color: {palette["text"]};
            }}
            [data-testid="stHeader"] svg,
            [data-testid="stSidebar"] svg,
            [data-testid="stExpander"] svg,
            [data-baseweb="select"] svg,
            [data-testid="stFileUploader"] svg,
            [data-testid="stNumberInputContainer"] svg,
            [data-testid="stTextInputRootElement"] svg {{
                color: {palette["text"]} !important;
            }}
            [data-testid="stHeader"] button,
            [data-testid="stSidebarCollapseButton"] button,
            [data-testid="stExpandSidebarButton"] button {{
                color: {palette["text"]} !important;
            }}
            [data-testid="stCaptionContainer"] p,
            .stApp .stCaption {{
                color: {palette["muted"]} !important;
            }}
            .stApp code {{
                background-color: {palette["soft"]} !important;
                color: {palette["primary_light"]} !important;
                padding: 0.12rem 0.35rem;
                border-radius: 6px;
            }}
            .pro-header {{
                background: {palette["header_bg"]};
                border: 1px solid {palette["header_border"]};
                border-left: 5px solid {palette["primary"]};
                border-radius: 16px;
                padding: 1.35rem 1.6rem;
                margin-bottom: 1rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 1rem;
                flex-wrap: wrap;
                box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
            }}
            .pro-header-left {{
                flex: 1 1 520px;
            }}
            .pro-eyebrow {{
                display: inline-block;
                background: {palette["badge_bg"]};
                color: {palette["badge_text"]} !important;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                padding: 0.24rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.55rem;
            }}
            .pro-title {{
                font-size: 1.95rem;
                font-weight: 800;
                color: {palette["text"]} !important;
                margin: 0;
                line-height: 1.18;
                letter-spacing: -0.02em;
            }}
            .pro-title span {{
                color: {palette["primary_light"]} !important;
            }}
            .pro-subtitle {{
                font-size: 0.96rem;
                color: {palette["muted"]} !important;
                margin: 0.35rem 0 0 0;
            }}
            .pro-header-right {{
                display: flex;
                flex-direction: column;
                align-items: flex-end;
                gap: 0.4rem;
            }}
            .pro-status {{
                background: {palette["ready_bg"]};
                color: {palette["ready_text"]} !important;
                font-size: 0.78rem;
                font-weight: 700;
                padding: 0.3rem 0.8rem;
                border-radius: 999px;
                border: 1px solid {palette["ready_text"]}33;
            }}
            .pro-meta {{
                font-size: 0.78rem;
                color: {palette["muted"]} !important;
            }}
            .node-link {{
                text-decoration: none !important;
                display: block;
                height: 100%;
                outline: none !important;
            }}
            .node-box {{
                background: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 12px;
                padding: 0.75rem 0.9rem;
                margin-bottom: 0.65rem;
                cursor: pointer;
                transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.15s ease;
            }}
            .node-link:hover .node-box {{
                border-color: {palette["primary"]};
                background: {palette["soft"]};
                transform: translateY(-1px);
            }}
            .stApp:not(:has(.step-anchor:target)) a[href="#langkah-1"] .node-box,
            .stApp:has(#langkah-1:target) a[href="#langkah-1"] .node-box,
            .stApp:has(#langkah-2:target) a[href="#langkah-2"] .node-box,
            .stApp:has(#langkah-3:target) a[href="#langkah-3"] .node-box,
            .stApp:has(#langkah-4:target) a[href="#langkah-4"] .node-box {{
                background: {palette["soft"]};
                border: 1.5px solid {palette["primary"]};
            }}
            .node-tag {{
                font-size: 0.72rem;
                font-weight: 700;
                color: {palette["primary_light"]} !important;
                letter-spacing: 0.04em;
                margin-bottom: 0.2rem;
            }}
            .node-name {{
                font-size: 0.95rem;
                font-weight: 700;
                color: {palette["text"]} !important;
                margin-bottom: 0.15rem;
            }}
            .node-desc {{
                font-size: 0.82rem;
                color: {palette["muted"]} !important;
                margin: 0;
            }}
            .section-heading {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {palette["text"]} !important;
                margin: 0 0 0.75rem 0;
            }}
            [data-testid="stVerticalBlockBorderWrapper"] {{
                background: {palette["card"]} !important;
                border-color: {palette["border"]} !important;
                border-radius: 16px !important;
            }}
            div[data-testid="stMetric"] {{
                background: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 14px;
                padding: 0.9rem 1rem;
            }}
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div,
            [data-baseweb="base-input"],
            [data-testid="stTextInputRootElement"] > div,
            [data-testid="stNumberInputContainer"] {{
                background-color: {palette["input_bg"]} !important;
                border-color: {palette["input_border"]} !important;
                color: {palette["text"]} !important;
            }}
            [data-baseweb="select"] span,
            [data-baseweb="input"] input,
            [data-baseweb="base-input"] input,
            [data-testid="stTextInputRootElement"] input,
            [data-testid="stChatInput"] textarea {{
                color: {palette["text"]} !important;
                -webkit-text-fill-color: {palette["text"]} !important;
            }}
            [data-testid="stTextInputRootElement"] input::placeholder,
            [data-testid="stChatInput"] textarea::placeholder {{
                color: {palette["muted"]} !important;
                -webkit-text-fill-color: {palette["muted"]} !important;
            }}
            [data-testid="stAlert"],
            [data-testid="stAlert"] > div,
            [data-testid="stAlertContainer"],
            [role="alert"] {{
                background-color: {palette["soft"]} !important;
                border-color: {palette["header_border"]} !important;
                color: {palette["text"]} !important;
                border-radius: 12px !important;
            }}
            [data-testid="stAlert"] p,
            [data-testid="stAlert"] span,
            [data-testid="stAlert"] div,
            [role="alert"] p,
            [role="alert"] span {{
                color: {palette["text"]} !important;
            }}
            .status-banner {{
                background: {palette["soft"]};
                border: 1px solid {palette["header_border"]};
                border-left: 4px solid {palette["primary"]};
                color: {palette["text"]};
                border-radius: 12px;
                padding: 0.9rem 1.1rem;
                font-size: 0.92rem;
                margin-top: 0.35rem;
            }}
            [data-baseweb="radio"] input:checked + div {{
                border-color: {palette["primary"]} !important;
            }}
            [data-baseweb="radio"] input:checked + div > div {{
                background-color: {palette["primary"]} !important;
            }}
            [data-testid="stExpander"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 14px !important;
            }}
            [data-testid="stExpander"] summary,
            [data-testid="stExpander"] summary p {{
                color: {palette["text"]} !important;
            }}
            [data-testid="stChatInput"] > div {{
                background-color: {palette["input_bg"]} !important;
                border-color: {palette["input_border"]} !important;
            }}
            [data-testid="stChatInput"] button,
            [data-testid="stChatInput"] button svg {{
                color: {palette["primary_light"]} !important;
            }}
            [data-testid="stChatMessage"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 12px !important;
            }}
            [data-testid="stFileUploaderDropzone"] {{
                background-color: {palette["input_bg"]} !important;
                border: 1px dashed {palette["input_border"]} !important;
                color: {palette["text"]} !important;
            }}
            [data-testid="stFileUploaderDropzone"] small,
            [data-testid="stFileUploaderDropzone"] span {{
                color: {palette["muted"]} !important;
            }}
            [data-testid="stFileUploaderDropzone"] button {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                color: {palette["text"]} !important;
            }}
            [data-testid="stNumberInputContainer"] button {{
                background-color: {palette["card"]} !important;
                color: {palette["text"]} !important;
                border-color: {palette["border"]} !important;
            }}
            [data-testid="stDataFrame"] {{
                border: 1px solid {palette["border"]};
                border-radius: 12px;
                overflow: hidden;
            }}
            .sidebar-menu-title {{
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {palette["muted"]} !important;
                margin: 0.25rem 0 0.75rem 0;
            }}
            [data-baseweb="popover"] > div,
            ul[role="listbox"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                color: {palette["text"]} !important;
            }}
            ul[role="listbox"] li {{
                color: {palette["text"]} !important;
            }}
            ul[role="listbox"] li:hover {{
                background-color: {palette["soft"]} !important;
            }}
            [data-baseweb="tab-list"] {{
                border-bottom: 1px solid {palette["border"]} !important;
            }}
            [data-baseweb="tab"] {{
                color: {palette["muted"]} !important;
            }}
            [data-baseweb="tab"][aria-selected="true"],
            [data-baseweb="tab"][aria-selected="true"] p {{
                color: {palette["primary_light"]} !important;
            }}
            .stButton > button[kind="primary"],
            .stButton > button[kind="primary"] p,
            .stButton > button[kind="primary"] span,
            .stDownloadButton > button[kind="primary"],
            .stDownloadButton > button[kind="primary"] p,
            .stDownloadButton > button[kind="primary"] span {{
                color: #FFFFFF !important;
            }}
            .stButton > button[kind="primary"],
            .stDownloadButton > button[kind="primary"] {{
                background-color: {palette["primary"]} !important;
                border-color: {palette["primary"]} !important;
                border-radius: 10px;
                font-weight: 600;
            }}
            .stButton > button[kind="primary"]:hover,
            .stDownloadButton > button[kind="primary"]:hover {{
                background-color: {palette["primary_dark"]} !important;
                border-color: {palette["primary_dark"]} !important;
            }}
            .stButton > button[kind="secondary"],
            .stDownloadButton > button[kind="secondary"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                color: {palette["text"]} !important;
                border-radius: 10px;
                font-weight: 600;
            }}
            .stButton > button[kind="secondary"] p,
            .stButton > button[kind="secondary"] span,
            .stDownloadButton > button[kind="secondary"] p,
            .stDownloadButton > button[kind="secondary"] span {{
                color: {palette["text"]} !important;
            }}
            .stButton > button[kind="secondary"]:hover,
            .stDownloadButton > button[kind="secondary"]:hover {{
                border-color: {palette["primary"]} !important;
                background-color: {palette["soft"]} !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, palette: Dict[str, object]) -> go.Figure:
    """Sesuaikan warna grafik Plotly dengan Mode Terang (Biru-Putih) atau Mode Gelap (Biru-Hitam)."""
    txt = palette["text"]
    muted = palette["muted"]
    fig.update_layout(
        plot_bgcolor=palette["chart_bg"],
        paper_bgcolor=palette["chart_bg"],
        font=dict(color=txt),
        title=dict(font=dict(color=txt)),
        legend=dict(font=dict(color=txt)),
        hoverlabel=dict(
            bgcolor=palette["card"],
            font=dict(color=txt),
            bordercolor=palette["primary"],
        ),
        xaxis=dict(
            gridcolor=palette["chart_grid"],
            zerolinecolor=palette["chart_line"],
            linecolor=palette["chart_line"],
            tickfont=dict(color=muted),
            title_font=dict(color=txt),
        ),
        yaxis=dict(
            gridcolor=palette["chart_grid"],
            zerolinecolor=palette["chart_line"],
            linecolor=palette["chart_line"],
            tickfont=dict(color=muted),
            title_font=dict(color=txt),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color=muted),
            title_font=dict(color=txt),
        ),
    )
    return fig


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


def load_sample_dataset(is_en: bool = False) -> Tuple[pd.DataFrame, str]:
    """Muat dataset contoh anggaran.csv jika tersedia, atau data internal."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_path = os.path.join(base_dir, "anggaran.csv")
    if os.path.exists(sample_path):
        return pd.read_csv(sample_path), "anggaran.csv"
    return pd.DataFrame(FALLBACK_SAMPLE_DATA, columns=["Date", "Pendapatan", "Belanja"]), tr(
        "Data Contoh APBD", "Regional Sample Data", is_en
    )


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
        return "t"
    if max_abs_value >= 1e9:
        return "b"
    if max_abs_value >= 1e6:
        return "m"
    if max_abs_value >= 1e4:
        return "k"
    return "full"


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
    method_key: str,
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

    if method_key == "linear":
        preds = linear_future
    elif method_key == "ma":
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
    method_key: str,
    rev_adj_pct: float,
    exp_adj_pct: float,
    min_reserve: float,
) -> pd.DataFrame:
    """Bangun tabel prediksi arus kas dan kebutuhan cadangan kas daerah."""
    future_dates = infer_future_dates(hist_df["Date"], horizon)
    hist_months = hist_df["Bulan"].to_numpy()
    future_months = future_dates.month.to_numpy()

    rev_base = forecast_values(hist_df["Pendapatan"].to_numpy(dtype=float), hist_months, future_months, horizon, method_key)
    exp_base = forecast_values(hist_df["Belanja"].to_numpy(dtype=float), hist_months, future_months, horizon, method_key)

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
            "Status_Key": np.where(net_sim >= 0, "surplus", "deficit"),
        }
    )


def build_rule_based_summary(
    ts_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    divisor: float,
    unit_suffix: str,
    currency: str,
    is_en: bool,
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

    if is_en:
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
        f"dan total belanja **{fmt_money(tot_out, divisor, unit_suffix, currency)}**, menghasilkan arus kas bersih **{fmt_money(tot_net, divisor, unit_suffix, currency)}**.\n"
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
    is_en: bool,
) -> str:
    """Jawab pertanyaan umum tentang data secara lokal jika API Key Gemini belum diisi."""
    q = question.lower()
    deficit_fc = forecast_df[forecast_df["Arus_Kas_Bersih"] < 0]
    worst_fc = forecast_df.loc[forecast_df["Arus_Kas_Bersih"].idxmin()]
    best_fc = forecast_df.loc[forecast_df["Arus_Kas_Bersih"].idxmax()]
    total_deficit_need = float(abs(deficit_fc["Arus_Kas_Bersih"].sum()))
    peak_shortfall = float(forecast_df["Kebutuhan_Tambahan_Kas"].max())

    if any(w in q for w in ["defisit", "deficit", "rawan", "kritis", "kurang", "minus", "risk", "shortfall"]):
        if deficit_fc.empty:
            return tr(
                "Berdasarkan skenario prediksi saat ini, tidak ada periode yang mengalami defisit arus kas bersih.",
                "Under the current forecast scenario, no upcoming periods show a net cashflow deficit.",
                is_en,
            )
        daftar = ", ".join(deficit_fc["Date"].dt.strftime("%b %Y").tolist())
        if is_en:
            return (
                f"Projected deficit periods are: **{daftar}**.\n\n"
                f"The largest deficit is expected in **{worst_fc['Date'].strftime('%b %Y')}** at "
                f"**{fmt_money(float(worst_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
            )
        return (
            f"Periode proyeksi yang mengalami defisit adalah: **{daftar}**.\n\n"
            f"Defisit terbesar diperkirakan terjadi pada **{worst_fc['Date'].strftime('%b %Y')}** sebesar "
            f"**{fmt_money(float(worst_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
        )

    if any(w in q for w in ["cadangan", "kebutuhan", "pembiayaan", "dana", "saldo", "reserve", "need", "balance", "cash"]):
        if is_en:
            return (
                f"Total accumulated deficit over the forecast horizon is **{fmt_money(total_deficit_need, divisor, unit_suffix, currency)}**, "
                f"and peak additional cash needed above the minimum reserve is **{fmt_money(peak_shortfall, divisor, unit_suffix, currency)}**."
            )
        return (
            f"Estimasi total akumulasi defisit selama horizon prediksi adalah **{fmt_money(total_deficit_need, divisor, unit_suffix, currency)}**, "
            f"dan puncak kebutuhan tambahan kas terhadap batas cadangan minimum adalah **{fmt_money(peak_shortfall, divisor, unit_suffix, currency)}**."
        )

    if any(w in q for w in ["surplus", "tertinggi", "terbaik", "naik", "highest", "best", "peak"]):
        if is_en:
            return (
                f"The highest projected surplus is expected in **{best_fc['Date'].strftime('%b %Y')}** at "
                f"**{fmt_money(float(best_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
            )
        return (
            f"Surplus proyeksi tertinggi diperkirakan terjadi pada **{best_fc['Date'].strftime('%b %Y')}** sebesar "
            f"**{fmt_money(float(best_fc['Arus_Kas_Bersih']), divisor, unit_suffix, currency)}**."
        )

    return build_rule_based_summary(ts_df, forecast_df, divisor, unit_suffix, currency, is_en)


# =====================================================
# 4. PENGATURAN TAMPILAN (TERANG / GELAP), BAHASA & HEADER
# =====================================================

if "display_mode_key" not in st.session_state:
    st.session_state["display_mode_key"] = "light"
if "ui_lang" not in st.session_state:
    st.session_state["ui_lang"] = "Bahasa Indonesia"

is_en = st.session_state["ui_lang"] == "English"
palette = DISPLAY_MODES[st.session_state["display_mode_key"]]
inject_theme_css(palette)

# Sidebar: Menu Navigasi Langkah 1-4 (Bersih & Rapi)
with st.sidebar:
    st.markdown(
        f'<div class="sidebar-menu-title">{tr("Menu Alur Analisis", "Analysis Flow Menu", is_en)}</div>',
        unsafe_allow_html=True,
    )
    sidebar_nodes = [
        ("langkah-1", tr("LANGKAH 01", "STEP 01", is_en), tr("Input Data", "Data Input", is_en), tr("Pilih sumber & unggah file", "Select source & upload file", is_en)),
        ("langkah-2", tr("LANGKAH 02", "STEP 02", is_en), tr("Mesin Prediksi", "Forecast Engine", is_en), tr("Metode, horizon & simulasi", "Method, horizon & scenario", is_en)),
        ("langkah-3", tr("LANGKAH 03", "STEP 03", is_en), tr("Visualisasi", "Visualization", is_en), tr("Grafik tren, saldo & proyeksi", "Trend, cash balance & forecast", is_en)),
        ("langkah-4", tr("LANGKAH 04", "STEP 04", is_en), tr("Ringkasan & Laporan", "Summary & Report", is_en), tr("Analisis, tanya jawab & ekspor", "Insights, Q&A & export", is_en)),
    ]
    for anchor_id, tag, title, desc in sidebar_nodes:
        st.markdown(
            f"""
            <a href="#{anchor_id}" class="node-link">
                <div class="node-box">
                    <div class="node-tag">{tag}</div>
                    <div class="node-name">{title}</div>
                    <p class="node-desc">{desc}</p>
                </div>
            </a>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    with st.expander(tr("Pengaturan Tambahan", "Extra Settings", is_en), expanded=False):
        currency_symbol = st.text_input(tr("Simbol Mata Uang:", "Currency Symbol:", is_en), value="Rp")
        env_api_key = resolve_gemini_api_key()
        manual_api_key = st.text_input(
            tr("Gemini API Key (Opsional)", "Gemini API Key (Optional)", is_en),
            value="",
            type="password",
            placeholder=tr("Kosongkan jika pakai mode standar", "Leave empty for standard mode", is_en),
            help=tr(
                "Jika diisi (atau ada di .env / Streamlit Secrets), analisis AI memakai Google Gemini.",
                "If provided (or set in .env / Streamlit Secrets), AI analysis uses Google Gemini.",
                is_en,
            ),
        )
        active_api_key = manual_api_key.strip() or env_api_key

# Header Profesional
st.markdown(
    f"""
    <div class="pro-header">
        <div class="pro-header-left">
            <div class="pro-eyebrow">{tr("Analisis Perbendaharaan & Arus Kas Daerah", "Regional Treasury & Cashflow Analytics", is_en)}</div>
            <h1 class="pro-title notranslate">AI CASHFLOW <span>PREDICTOR</span></h1>
            <p class="pro-subtitle">{tr("AI Prediksi Arus Kas dan Kebutuhan Keuangan Daerah", "AI Cashflow Prediction & Regional Financial Needs", is_en)}</p>
        </div>
        <div class="pro-header-right">
            <div class="pro-status">{tr("● Sistem Siap", "● System Ready", is_en)}</div>
            <div class="pro-meta">{tr("APBD • Proyeksi Likuiditas • Simulasi Fiskal", "Regional Budget • Liquidity Forecast • Fiscal Simulation", is_en)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Toolbar Ringkas: Bahasa | Mode Gelap/Terang | Ekspor Laporan
top_c1, top_c2, top_c3 = st.columns([1.2, 1.3, 1.5])
with top_c1:
    lang_opts = ["Bahasa Indonesia", "English"]
    language = st.selectbox(
        tr("Bahasa", "Language", is_en),
        lang_opts,
        index=lang_opts.index(st.session_state["ui_lang"]),
        label_visibility="collapsed",
    )
    if language != st.session_state["ui_lang"]:
        st.session_state["ui_lang"] = language
        st.rerun()
with top_c2:
    mode_keys = list(DISPLAY_MODES.keys())
    chosen_mode_key = st.selectbox(
        tr("Mode Tampilan", "Display Mode", is_en),
        mode_keys,
        index=mode_keys.index(st.session_state["display_mode_key"]),
        format_func=lambda k: DISPLAY_MODES[k]["label_en" if is_en else "label_id"],
        label_visibility="collapsed",
    )
    if chosen_mode_key != st.session_state["display_mode_key"]:
        st.session_state["display_mode_key"] = chosen_mode_key
        st.rerun()

top_export_slot = top_c3.empty()

# =====================================================
# 5. BAGIAN 1: PILIH JENIS ANALISIS & SUMBER DATA
# =====================================================

st.markdown('<div id="langkah-1" class="step-anchor"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.markdown(
        f'<p class="section-heading">1. {tr("Pilih jenis analisis & sumber data", "Select analysis mode & data source", is_en)}</p>',
        unsafe_allow_html=True,
    )

    s_col1, s_col2 = st.columns([1.4, 1.6])
    with s_col1:
        source_mode_key = st.radio(
            tr("Sumber Data:", "Data Source:", is_en),
            ["sample", "upload"],
            format_func=lambda k: (
                tr("Gunakan Data Contoh Daerah (anggaran.csv)", "Use Regional Sample Data (anggaran.csv)", is_en)
                if k == "sample"
                else tr("Unggah File Sendiri (Excel / CSV)", "Upload Your Own File (Excel / CSV)", is_en)
            ),
            horizontal=False,
        )
        sample_df_preview, _ = load_sample_dataset(is_en)
        st.download_button(
            label=tr("Unduh Template Excel Contoh (.xlsx)", "Download Sample Excel Template (.xlsx)", is_en),
            data=to_excel_bytes({"Data_Arus_Kas": sample_df_preview}),
            file_name="template_arus_kas_daerah.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    raw_df: Optional[pd.DataFrame] = None
    dataset_label = ""
    with s_col2:
        if source_mode_key == "upload":
            uploaded_file = st.file_uploader(
                tr("Unggah dataset keuangan (.xlsx, .xls, .csv)", "Upload financial dataset (.xlsx, .xls, .csv)", is_en),
                type=["xlsx", "xls", "csv"],
            )
            if uploaded_file is not None:
                try:
                    raw_df = load_uploaded_file(uploaded_file)
                    dataset_label = uploaded_file.name
                except Exception as exc:
                    st.error(f"{tr('Gagal membaca file', 'Failed to read file', is_en)}: {exc}")
                    st.stop()
            else:
                st.info(
                    tr(
                        "Silakan unggah file Excel/CSV atau pilih data contoh di sebelah kiri.",
                        "Please upload an Excel/CSV file or choose the sample dataset on the left.",
                        is_en,
                    )
                )
                st.stop()
        else:
            raw_df, dataset_label = load_sample_dataset(is_en)
            st.markdown(
                f'<div class="status-banner">✓ {tr("Menggunakan dataset aktif", "Active dataset", is_en)}: '
                f'<strong>{dataset_label}</strong> ({len(raw_df)} {tr("baris", "rows", is_en)})</div>',
                unsafe_allow_html=True,
            )

if raw_df is None or raw_df.empty:
    st.error(tr("Dataset kosong atau tidak dapat diproses.", "Dataset is empty or cannot be processed.", is_en))
    st.stop()

detected = auto_detect_schema(raw_df)
all_cols = list(raw_df.columns)
NONE_DATE_KEY = "__NONE_DATE__"
NONE_CAT_KEY = "__NONE_CAT__"
date_choices = [NONE_DATE_KEY] + all_cols
cat_choices = [NONE_CAT_KEY] + all_cols

with st.expander(tr("Sesuaikan Mapping Kolom & Skala Satuan (Fleksibel)", "Customize Column Mapping & Unit Scale (Flexible)", is_en), expanded=False):
    m1, m2, m3, m4, m5 = st.columns(5)
    default_date_idx = date_choices.index(detected["date"]) if detected["date"] in date_choices else 0
    date_col_sel = m1.selectbox(
        tr("Kolom Tanggal / Periode", "Date / Period Column", is_en),
        date_choices,
        index=default_date_idx,
        format_func=lambda k: tr("(Tidak ada / Mode Kategori)", "(None / Category Mode)", is_en) if k == NONE_DATE_KEY else k,
    )
    date_col = None if date_col_sel == NONE_DATE_KEY else date_col_sel

    inflow_idx = all_cols.index(detected["inflow"]) if detected["inflow"] in all_cols else 0
    inflow_col = m2.selectbox(tr("Kas Masuk / Pendapatan / Budget", "Cash Inflow / Revenue / Budget", is_en), all_cols, index=inflow_idx)

    outflow_idx = (
        all_cols.index(detected["outflow"])
        if detected["outflow"] in all_cols
        else min(1, len(all_cols) - 1)
    )
    outflow_col = m3.selectbox(tr("Kas Keluar / Belanja / Actual", "Cash Outflow / Spending / Actual", is_en), all_cols, index=outflow_idx)

    default_cat_idx = cat_choices.index(detected["category"]) if detected["category"] in cat_choices else 0
    cat_col_sel = m4.selectbox(
        tr("Kategori / Wilayah (Opsional)", "Category / Region (Optional)", is_en),
        cat_choices,
        index=default_cat_idx,
        format_func=lambda k: tr("(Tidak ada)", "(None)", is_en) if k == NONE_CAT_KEY else k,
    )
    cat_col = None if cat_col_sel == NONE_CAT_KEY else cat_col_sel

    sample_max = float(
        max(
            clean_numeric_series(raw_df[inflow_col]).abs().max(skipna=True) or 0,
            clean_numeric_series(raw_df[outflow_col]).abs().max(skipna=True) or 0,
        )
    )
    scale_keys = list(SCALE_OPTIONS.keys())
    scale_key = m5.selectbox(
        tr("Skala Angka", "Number Scale", is_en),
        scale_keys,
        index=scale_keys.index(infer_scale_key(sample_max)),
        format_func=lambda k: SCALE_OPTIONS[k][3 if is_en else 2],
    )
    divisor, unit_suffix, scale_label_id, scale_label_en = SCALE_OPTIONS[scale_key]
    scale_label = scale_label_en if is_en else scale_label_id

filtered_df = raw_df.copy()
if cat_col is not None and date_col is not None:
    ALL_CAT_KEY = "__ALL_CATS__"
    cats = [ALL_CAT_KEY] + sorted(filtered_df[cat_col].dropna().astype(str).unique().tolist())
    chosen_cat = st.selectbox(
        f"Filter {cat_col}:",
        cats,
        format_func=lambda k: tr("Semua", "All", is_en) if k == ALL_CAT_KEY else k,
    )
    if chosen_cat != ALL_CAT_KEY:
        filtered_df = filtered_df[filtered_df[cat_col].astype(str) == chosen_cat]

# =====================================================
# 6. MODE TIME-SERIES ARUS KAS & PREDIKSI DAERAH
# =====================================================

if date_col is not None:
    st.markdown('<div id="langkah-2" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">2. {tr("Pengaturan Prediksi & Simulasi Kebutuhan Kas", "Forecast Settings & Cash Needs Simulation", is_en)}</p>',
            unsafe_allow_html=True,
        )
        p1, p2, p3 = st.columns(3)
        horizon = p1.slider(
            tr("Horizon Prediksi (Periode ke depan)", "Forecast Horizon (Periods ahead)", is_en),
            min_value=3,
            max_value=24,
            value=12,
            step=1,
        )
        method_keys = ["seasonal", "ma", "linear"]
        method_labels = {
            "seasonal": tr("Trend + Musiman", "Trend + Seasonal", is_en),
            "ma": "Moving Average",
            "linear": tr("Regresi Linear", "Linear Regression", is_en),
        }
        forecast_method_key = p2.selectbox(
            tr("Metode Prediksi", "Forecast Method", is_en),
            method_keys,
            format_func=lambda k: method_labels[k],
        )
        rev_adj_pct = p3.slider(
            tr("Simulasi Pertumbuhan Pendapatan (%)", "Revenue Growth Simulation (%)", is_en),
            -30,
            30,
            0,
            step=1,
        )

        p4, p5, p6 = st.columns(3)
        exp_adj_pct = p4.slider(
            tr("Simulasi Perubahan Belanja (%)", "Spending Change Simulation (%)", is_en),
            -30,
            30,
            0,
            step=1,
        )
        unit_disp = unit_suffix or tr("Satuan Asli", "Original Unit", is_en)
        initial_cash_scaled = p5.number_input(
            f"{tr('Saldo Kas Awal Daerah', 'Initial Regional Cash Balance', is_en)} ({unit_disp})",
            min_value=0.0,
            value=0.0,
            step=10.0,
        )
        min_reserve_scaled = p6.number_input(
            f"{tr('Target Cadangan Kas Minimum', 'Minimum Cash Reserve Target', is_en)} ({unit_disp})",
            min_value=0.0,
            value=0.0,
            step=10.0,
        )
        initial_cash = initial_cash_scaled * divisor
        min_reserve = min_reserve_scaled * divisor

    ts_df = prepare_timeseries_cashflow(filtered_df, date_col, inflow_col, outflow_col, initial_cash)
    if ts_df.empty:
        st.error(
            tr(
                "Data tanggal atau angka tidak valid. Silakan periksa mapping kolom.",
                "Invalid date or numeric data. Please check column mapping.",
                is_en,
            )
        )
        st.stop()

    forecast_df = build_cashflow_forecast(
        ts_df, horizon, forecast_method_key, rev_adj_pct, exp_adj_pct, min_reserve
    )
    forecast_df["Status"] = np.where(
        forecast_df["Status_Key"] == "surplus",
        tr("Proyeksi Surplus", "Projected Surplus", is_en),
        tr("Proyeksi Defisit", "Projected Deficit", is_en),
    )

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
        label=tr("Pilih & Unduh Laporan (.xlsx)", "Export & Download Report (.xlsx)", is_en),
        data=export_bytes,
        file_name="laporan_prediksi_arus_kas.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        tr("Total Pendapatan Historis", "Total Historical Revenue", is_en),
        fmt_money(total_pendapatan, divisor, unit_suffix, currency_symbol),
    )
    k2.metric(
        tr("Total Belanja Historis", "Total Historical Spending", is_en),
        fmt_money(total_belanja, divisor, unit_suffix, currency_symbol),
    )
    k3.metric(
        tr("Arus Kas Bersih Historis", "Historical Net Cashflow", is_en),
        fmt_money(total_net, divisor, unit_suffix, currency_symbol),
        delta=f"{tr('Proyeksi', 'Forecast', is_en)} {horizon} {tr('prd', 'prds', is_en)}: {fmt_money(pred_net, divisor, unit_suffix, currency_symbol)}",
    )
    k4.metric(
        tr("Estimasi Kebutuhan Dana / Defisit", "Estimated Financing / Deficit Need", is_en),
        fmt_money(need_amount, divisor, unit_suffix, currency_symbol),
        delta=f"{len(deficit_periods)} {tr('periode defisit', 'deficit periods', is_en)}",
        delta_color="inverse" if len(deficit_periods) > 0 else "normal",
    )

    st.markdown('<div id="langkah-3" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">3. {tr("Visualisasi Arus Kas & Hasil Prediksi", "Cashflow Visualization & Forecast Results", is_en)}</p>',
            unsafe_allow_html=True,
        )

        tab_v1, tab_v2, tab_v3 = st.tabs(
            [
                tr("Tren Historis & Prediksi", "Historical Trend & Forecast", is_en),
                tr("Surplus / Defisit & Saldo Kas", "Surplus / Deficit & Cash Balance", is_en),
                tr("Tabel Data & Proyeksi", "Data & Forecast Table", is_en),
            ]
        )

        hist_lbl = tr("Historis", "Historical", is_en)
        fc_lbl = tr("Prediksi", "Forecast", is_en)
        surplus_lbl = tr("Proyeksi Surplus", "Projected Surplus", is_en)
        deficit_lbl = tr("Proyeksi Defisit", "Projected Deficit", is_en)

        with tab_v1:
            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=ts_df["Date"],
                    y=ts_df["Pendapatan"] / divisor,
                    mode="lines",
                    name=f"{inflow_col} ({hist_lbl})",
                    line=dict(color=palette["inflow"], width=2.2),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=ts_df["Date"],
                    y=ts_df["Belanja"] / divisor,
                    mode="lines",
                    name=f"{outflow_col} ({hist_lbl})",
                    line=dict(color=palette["outflow"], width=2.2),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["Date"],
                    y=forecast_df["Pendapatan"] / divisor,
                    mode="lines+markers",
                    name=f"{inflow_col} ({fc_lbl})",
                    line=dict(color=palette["inflow"], width=2.8, dash="dash"),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=forecast_df["Date"],
                    y=forecast_df["Belanja"] / divisor,
                    mode="lines+markers",
                    name=f"{outflow_col} ({fc_lbl})",
                    line=dict(color=palette["outflow"], width=2.8, dash="dash"),
                )
            )
            fig_fc.update_layout(
                title=f"{hist_lbl} vs {fc_lbl}: {inflow_col} & {outflow_col} ({unit_suffix or currency_symbol})",
                xaxis_title=tr("Periode", "Period", is_en),
                yaxis_title=f"{tr('Nilai', 'Value', is_en)} ({unit_suffix or currency_symbol})",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly_figure(fig_fc, palette), width="stretch")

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
                        surplus_lbl: palette["surplus"],
                        deficit_lbl: palette["outflow"],
                    },
                    title=tr("Proyeksi Surplus / Defisit per Periode", "Projected Surplus / Deficit per Period", is_en),
                    labels={
                        "Net_Disp": f"{tr('Arus Kas Bersih', 'Net Cashflow', is_en)} ({unit_suffix or currency_symbol})",
                        "Date": tr("Periode", "Period", is_en),
                    },
                )
                fig_bar.add_hline(y=0, line_dash="dash", line_color=palette["muted"])
                st.plotly_chart(style_plotly_figure(fig_bar, palette), width="stretch")

            with c_right:
                fig_cash = go.Figure()
                fig_cash.add_trace(
                    go.Scatter(
                        x=forecast_df["Date"],
                        y=forecast_df["Saldo_Kas"] / divisor,
                        mode="lines+markers",
                        fill="tozeroy",
                        name=tr("Proyeksi Saldo Kas", "Projected Cash Balance", is_en),
                        line=dict(color=palette["primary_light"], width=2.5),
                    )
                )
                if min_reserve > 0:
                    fig_cash.add_hline(
                        y=min_reserve / divisor,
                        line_dash="dot",
                        line_color="#F59E0B",
                        annotation_text=tr("Cadangan Kas Minimum", "Minimum Cash Reserve", is_en),
                    )
                fig_cash.update_layout(
                    title=tr("Proyeksi Posisi Saldo Kas Daerah", "Projected Regional Cash Balance", is_en),
                    xaxis_title=tr("Periode", "Period", is_en),
                    yaxis_title=f"{tr('Saldo Kas', 'Cash Balance', is_en)} ({unit_suffix or currency_symbol})",
                    hovermode="x unified",
                )
                st.plotly_chart(style_plotly_figure(fig_cash, palette), width="stretch")

        with tab_v3:
            fc_disp = forecast_df[
                ["Date", "Pendapatan", "Belanja", "Arus_Kas_Bersih", "Saldo_Kas", "Kebutuhan_Tambahan_Kas", "Status"]
            ].copy()
            for col in ["Pendapatan", "Belanja", "Arus_Kas_Bersih", "Saldo_Kas", "Kebutuhan_Tambahan_Kas"]:
                fc_disp[col] = fc_disp[col] / divisor
            fc_disp["Date"] = fc_disp["Date"].dt.strftime("%Y-%m-%d")

            col_rename = {
                "Date": tr("Tanggal", "Date", is_en),
                "Pendapatan": tr("Pendapatan", "Revenue", is_en),
                "Belanja": tr("Belanja", "Spending", is_en),
                "Arus_Kas_Bersih": tr("Arus Kas Bersih", "Net Cashflow", is_en),
                "Saldo_Kas": tr("Saldo Kas", "Cash Balance", is_en),
                "Kebutuhan_Tambahan_Kas": tr("Kebutuhan Tambahan Kas", "Additional Cash Need", is_en),
                "Status": "Status",
            }
            fc_disp = fc_disp.rename(columns=col_rename)
            num_cols_disp = [col_rename[c] for c in ["Pendapatan", "Belanja", "Arus_Kas_Bersih", "Saldo_Kas", "Kebutuhan_Tambahan_Kas"]]
            st.dataframe(
                fc_disp.style.format({c: "{:,.2f}" for c in num_cols_disp}),
                width="stretch",
            )

    st.markdown('<div id="langkah-4" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">4. {tr("Ringkasan Analisis, Tanya Data & Laporan", "Analysis Summary, Data Q&A & Report", is_en)}</p>',
            unsafe_allow_html=True,
        )

        st.markdown(build_rule_based_summary(ts_df, forecast_df, divisor, unit_suffix, currency_symbol, is_en))

        col_btn1, _ = st.columns([1.4, 2.6])
        if col_btn1.button(tr("Buat Analisis Mendalam (Gemini AI)", "Generate Deep Analysis (Gemini AI)", is_en), type="primary"):
            client = get_gemini_client(active_api_key)
            if not client:
                st.info(
                    tr(
                        "Ringkasan otomatis di atas sudah siap digunakan. Jika ingin memakai analisis AI dari Google Gemini, "
                        "masukkan `GEMINI_API_KEY` di `.env`, Streamlit Secrets, atau panel samping.",
                        "The automated summary above is ready to use. To enable additional Google Gemini AI commentary, "
                        "set `GEMINI_API_KEY` in `.env`, Streamlit Secrets, or the sidebar.",
                        is_en,
                    )
                )
            else:
                with st.spinner(tr("Menyusun analisis dengan Gemini...", "Generating analysis with Gemini...", is_en)):
                    fc_summary = forecast_df.assign(Date=forecast_df["Date"].dt.strftime("%Y-%m")).to_string(index=False)
                    prompt = f"""
You are a regional treasury & public finance analyst.
Analyze the historical summary and cashflow forecast below (original values, display scale {scale_label}):

Historical Summary:
- Total Revenue: {total_pendapatan:,.2f}
- Total Spending: {total_belanja:,.2f}
- Net Cashflow: {total_net:,.2f}

Forecast Table ({method_labels[forecast_method_key]}, {horizon} periods):
{fc_summary}

Write a structured analysis in {'English' if is_en else 'Bahasa Indonesia'} covering:
1. Cashflow Condition Summary
2. Deficit-Prone Periods & Spending Spikes
3. Estimated Regional Financing / Cash Needs
4. Cash Management Recommendations
Do not invent figures beyond the supplied data.
"""
                    try:
                        resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
                        st.session_state["gemini_report"] = resp.text
                    except Exception as exc:
                        st.error(f"Gemini API Error: {exc}")

        if st.session_state.get("gemini_report"):
            st.markdown(st.session_state["gemini_report"])

        st.divider()
        st.markdown(f"**{tr('Tanya Jawab Data Arus Kas', 'Cashflow Data Q&A', is_en)}**")
        if "qa_history" not in st.session_state:
            st.session_state["qa_history"] = []

        for msg in st.session_state["qa_history"]:
            st.chat_message(msg["role"]).markdown(msg["content"])

        user_q = st.chat_input(
            tr(
                "Contoh: Bulan apa yang paling rawan defisit? / Berapa cadangan kas ideal?",
                "Example: Which month has the highest deficit risk? / What is the ideal cash reserve?",
                is_en,
            )
        )
        if user_q:
            st.session_state["qa_history"].append({"role": "user", "content": user_q})
            st.chat_message("user").markdown(user_q)

            client = get_gemini_client(active_api_key)
            if client:
                with st.spinner(tr("Menyiapkan jawaban...", "Preparing answer...", is_en)):
                    try:
                        fc_txt = forecast_df.assign(Date=forecast_df["Date"].dt.strftime("%Y-%m")).to_string(index=False)
                        q_prompt = (
                            f"Answer the following question based on this regional cashflow forecast data:\n"
                            f"{fc_txt}\n\nQuestion: {user_q}\nRespond concisely and clearly in {language}."
                        )
                        ans = client.models.generate_content(model=MODEL_NAME, contents=q_prompt).text
                    except Exception as exc:
                        ans = f"{tr('Gagal memanggil Gemini API', 'Gemini API call failed', is_en)} ({exc}).\n\n" + answer_question_offline(
                            user_q, ts_df, forecast_df, divisor, unit_suffix, currency_symbol, is_en
                        )
            else:
                ans = answer_question_offline(user_q, ts_df, forecast_df, divisor, unit_suffix, currency_symbol, is_en)

            st.session_state["qa_history"].append({"role": "assistant", "content": ans})
            st.chat_message("assistant").markdown(ans)

# =====================================================
# 7. MODE KATEGORI (FALLBACK BUDGET VS ACTUALS)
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
        st.error(tr("Kolom numerik tidak valid atau kosong.", "Numeric columns are invalid or empty.", is_en))
        st.stop()

    work_df["Variance"] = work_df["Actual"] - work_df["Budget"]
    work_df["Variance %"] = (work_df["Variance"] / work_df["Budget"].replace(0, np.nan)) * 100.0

    total_budget = float(work_df["Budget"].sum())
    total_actual = float(work_df["Actual"].sum())
    total_variance = total_actual - total_budget

    top_export_slot.download_button(
        label=tr("Pilih & Unduh Laporan (.xlsx)", "Export & Download Report (.xlsx)", is_en),
        data=to_excel_bytes({"Analisis_Kategori": work_df}),
        file_name="laporan_budget_actuals.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )

    st.markdown('<div id="langkah-2" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">2. {tr("Simulasi Kebutuhan Anggaran (Mode Kategori)", "Budget Needs Simulation (Category Mode)", is_en)}</p>',
            unsafe_allow_html=True,
        )
        adj_cat_pct = st.slider(
            tr("Proyeksi Penyesuaian Anggaran Periode Berikutnya (%)", "Next Period Budget Adjustment Projection (%)", is_en),
            -30,
            30,
            5,
            step=1,
        )

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Total {inflow_col}", fmt_money(total_budget, divisor, unit_suffix, currency_symbol))
    c2.metric(f"Total {outflow_col}", fmt_money(total_actual, divisor, unit_suffix, currency_symbol))
    c3.metric(tr("Total Selisih (Variance)", "Total Variance", is_en), fmt_money(total_variance, divisor, unit_suffix, currency_symbol))

    st.markdown('<div id="langkah-3" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">3. {tr("Visualisasi Variance per Kategori", "Variance Visualization by Category", is_en)}</p>',
            unsafe_allow_html=True,
        )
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
            title=f"{tr('Variance per', 'Variance by', is_en)} {cat_label}",
            text_auto=".2s",
            color_continuous_scale=[palette["surplus"], "#FACC15", palette["outflow"]],
        )
        st.plotly_chart(style_plotly_figure(fig_bar, palette), width="stretch")

    st.markdown('<div id="langkah-4" class="step-anchor"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<p class="section-heading">4. {tr("Ringkasan & Tanya Data", "Summary & Data Q&A", is_en)}</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- Total **{inflow_col}**: **{fmt_money(total_budget, divisor, unit_suffix, currency_symbol)}**\n"
            f"- Total **{outflow_col}**: **{fmt_money(total_actual, divisor, unit_suffix, currency_symbol)}**\n"
            f"- {tr('Selisih (**Variance**)', 'Total **Variance**', is_en)}: **{fmt_money(total_variance, divisor, unit_suffix, currency_symbol)}**"
        )
        if st.button(tr("Buat Analisis Gemini AI", "Generate Gemini AI Analysis", is_en), type="primary"):
            client = get_gemini_client(active_api_key)
            if not client:
                st.info(
                    tr(
                        "Masukkan `GEMINI_API_KEY` di `.env` atau sidebar jika ingin mengaktifkan analisis Gemini.",
                        "Enter `GEMINI_API_KEY` in `.env` or the sidebar to enable Gemini analysis.",
                        is_en,
                    )
                )
            else:
                with st.spinner(tr("Gemini sedang menganalisis...", "Gemini is analyzing...", is_en)):
                    try:
                        prompt = f"Analyze this Budget vs Actual data in {language}:\n{work_df.to_string(index=False)}"
                        resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
                        st.markdown(resp.text)
                    except Exception as exc:
                        st.error(f"Gemini API Error: {exc}")
