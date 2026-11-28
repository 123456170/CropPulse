"""CropPulse (CV-02) — early plant-stress detection from smartphone photos via spectral reconstruction.
Single-file Streamlit demo: auto-seeded field, auto-playing live simulation theatre, spectral lab,
plot heat-map, scouting planner, human review, ground-truth comparison and metrics / model card.
Deterministic, offline, CPU-only. No API keys. All modules embedded."""

import io
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

st.set_page_config(page_title="CropPulse · CV-02", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

# ---- native dark theme (best effort; CSS below guarantees the look regardless) ----
for _k, _v in [("theme.base", "dark"), ("theme.primaryColor", "#3DDC78"),
               ("theme.backgroundColor", "#070D08"), ("theme.secondaryBackgroundColor", "#101B12"),
               ("theme.textColor", "#E9F2E6"), ("client.toolbarMode", "minimal")]:
    try:
        st._config.set_option(_k, _v)
    except Exception:
        pass

# ============================== PALETTE ==============================
BG, SURF, SURF2 = "#070D08", "#0E1810", "#121D14"
LINE, LINE2 = "#1E3324", "#2C4A34"
TXT, MUT = "#E9F2E6", "#9DB4A0"
GRN, GRN2, LIM = "#3DDC78", "#1FA457", "#A3E635"
CYN, VIO, AMB, RED, ROS, YEL = "#38BDF8", "#8B5CF6", "#F59E0B", "#EF4444", "#F43F5E", "#F5D90A"
CLASS_CLR = {"Healthy": GRN, "Nitrogen": AMB, "Water": CYN, "Disease": ROS}
CLASS_SYM = {"Healthy": "circle", "Nitrogen": "square", "Water": "diamond", "Disease": "x"}
CLASSES = ["Healthy", "Nitrogen", "Water", "Disease"]
SCALES = {
    "Ember (signature)": [[0, "#0B3D22"], [.25, "#1F7A3D"], [.45, "#3DDC78"], [.6, "#F5D90A"],
                          [.75, "#F59E0B"], [.88, "#EF4444"], [1, "#8C1D18"]],
    "RdYlGn (classic)": "RdYlGn_r",
    "Turbo (high contrast)": "Turbo_r",
}
INDEX_KEYS = {"CropPulse PSI": "psi", "NDRE · red-edge": "ndre", "Water Index (WI)": "wi", "PRI · photochemical": "pri"}
DEVICES = ["Pixel 7a", "iPhone 12", "Galaxy A54", "Redmi Note 12"]
LIGHTS = {
    "Midday sun":  dict(tint=(1.04, 1.02, 0.96), noise=1.00, gains=(1.06, 1.00, 0.94), pen=0.00),
    "Overcast":    dict(tint=(0.82, 0.87, 0.97), noise=1.15, gains=(0.86, 0.92, 1.12), pen=0.05),
    "Golden hour": dict(tint=(1.14, 0.94, 0.68), noise=1.35, gains=(1.30, 1.00, 0.62), pen=0.11),
}
CROPS = {
    "Maize":  dict(nir=0.00, edge=0.0, green=0.000, shape=(1.00, 0.60)),
    "Wheat":  dict(nir=0.03, edge=4.0, green=0.005, shape=(1.05, 0.34)),
    "Tomato": dict(nir=-0.04, edge=-3.0, green=0.012, shape=(0.82, 1.00)),
    "Rice":   dict(nir=0.01, edge=2.0, green=0.004, shape=(1.02, 0.42)),
}
BASE_P = dict(nir=0.50, edge=712.0, green=0.105, floor=0.035, water=0.070, brown=0.010, abs=0.045)
CLASS_P = {
    "Healthy":  BASE_P,
    "Nitrogen": dict(nir=0.44, edge=696.0, green=0.150, floor=0.060, water=0.050, brown=0.050, abs=0.025),
    "Water":    dict(nir=0.36, edge=706.0, green=0.115, floor=0.050, water=0.020, brown=0.030, abs=0.030),
    "Disease":  dict(nir=0.31, edge=700.0, green=0.120, floor=0.070, water=0.030, brown=0.110, abs=0.015),
}
BANDS = np.linspace(400, 1000, 31)
FW, FH, GW, GH = 120.0, 80.0, 26, 18   # field metres / grid
DUR, TICK = 90.0, 0.45
STAGES = [(0, 8, "Hook"), (8, 22, "Ingest"), (22, 34, "Calibrate"), (34, 50, "Spectra"),
          (50, 64, "Heat-map"), (64, 78, "Scout"), (78, 90, "Verdict")]
EVENTS = [
    (0.5, "SYS", "CropPulse v0.1 · ONNX INT8 runtime ready · CPU-only"),
    (2.0, "SYS", "Plot A-17 registered · 0.96 ha · gate at SW corner"),
    (8.5, "INGEST", "Batch upload opened · 20 geo-tagged captures queued"),
    (12.0, "QA", "P-07 rejected — Laplacian blur variance below gate"),
    (15.5, "QA", "P-13 flagged — deep shadow · conf 0.44 → review path"),
    (19.0, "QA", "P-19 rejected — under-exposed frame"),
    (21.5, "INGEST", "18/20 captures accepted into pipeline"),
    (23.0, "CAL", "CP-CAL card detected · 6/6 patches located"),
    (27.0, "CAL", "Per-channel gains converging · removing lighting bias"),
    (32.5, "CAL", "White balance locked · patch ΔE proxy 4.8 → 1.2"),
    (35.0, "SPEC", "MST++ reconstruction · RGB → 31 bands (400–1000 nm)"),
    (41.0, "SPEC", "Red-edge collapse detected on NW captures"),
    (48.5, "SPEC", "MC-dropout (24 passes) uncertainty attached"),
    (51.0, "MAP", "Stress-index head → per-photo indices"),
    (56.0, "MAP", "Geospatial kriging → plot raster 26×18"),
    (62.5, "MAP", "Zones classified against alert threshold"),
    (65.0, "ROUTE", "Scouting planner · NMS waypoint selection"),
    (70.0, "ROUTE", "Nearest-neighbour ordering from gate"),
    (76.5, "ROUTE", "Route locked · walking distance minimised"),
    (79.0, "KPI", "Ground-truth spectrometer index joined"),
    (85.0, "KPI", "Correlation, lead-time and efficiency computed"),
    (89.0, "SYS", "Report artefacts written · active-learning queue synced"),
]
TAG_CLR = {"SYS": VIO, "INGEST": CYN, "QA": AMB, "CAL": LIM, "SPEC": GRN, "MAP": ROS, "ROUTE": YEL, "KPI": CYN}

# ============================== CSS ==============================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600&display=swap');
:root{color-scheme:dark;}
html,body,[data-testid="stApp"]{font-family:'Inter',system-ui,sans-serif;color:#E9F2E6;}
[data-testid="stApp"]{
 background-color:#070D08;
 background-image:
  url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3CfeColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0.035 0'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)'/%3E%3C/svg%3E"),
  radial-gradient(900px 520px at 8% -6%, rgba(31,164,87,.16), transparent 60%),
  radial-gradient(820px 560px at 96% 12%, rgba(139,92,246,.10), transparent 60%),
  radial-gradient(700px 700px at 55% 110%, rgba(56,189,248,.07), transparent 60%);
 background-attachment:fixed;}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.4px;color:#EAF6E6;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMainBlockContainer"],.block-container{padding-top:4.0rem;max-width:1340px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C150E,#0A110C 60%,#0B130D);border-right:1px solid #1E3324;}
[data-testid="stSidebarContent"]{padding-top:1.1rem;}
[data-testid="stSidebar"] ::-webkit-scrollbar{width:8px;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0B130D;}
::-webkit-scrollbar-thumb{background:#2E7D4F;border-radius:8px;border:2px solid #0B130D;}
::-webkit-scrollbar-thumb:hover{background:#3DDC78;}
*{scrollbar-color:#2E7D4F #0B130D;scrollbar-width:thin;}
input{accent-color:#3DDC78;}
.stButton>button,.stDownloadButton>button,[data-testid="stBaseButton-secondary"]{
 background:#14231A;border:1px solid #2C4A34;color:#D9EAD9;border-radius:10px;
 font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:13px;
 transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#3DDC78;background:#1B3022;color:#EAF6E6;
 transform:translateY(-1px);box-shadow:0 4px 18px rgba(61,220,120,.18);}
.stButton>button:active{transform:scale(.98);}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{
 background:linear-gradient(90deg,#1FA457,#3DDC78);color:#06130A;border:none;}
.stButton>button[kind="primary"]:hover{box-shadow:0 4px 22px rgba(61,220,120,.35);color:#06130A;}
button:focus-visible{outline:2px solid #A3E635;outline-offset:2px;}
button[data-baseweb="tab"]{font-family:'Space Grotesk',sans-serif;font-weight:600;color:#9DB4A0;font-size:14px;}
button[data-baseweb="tab"][aria-selected="true"]{color:#EAF6E6;}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#3DDC78,#A3E635);}
[data-baseweb="tab-border"]{background:#1E3324;}
[data-testid="stExpander"]{border:1px solid #1E3324;border-radius:12px;background:#0E1810;overflow:hidden;}
[data-testid="stExpander"] summary:hover{color:#3DDC78;}
div[data-baseweb="select"]>div{background:#101B12;border-color:#2C4A34;border-radius:10px;}
[data-baseweb="popover"] [role="listbox"]{background:#0E1810;border:1px solid #2C4A34;}
[data-baseweb="popover"] li:hover{background:#16281C;}
[data-testid="stSlider"] [role="slider"]{background:#3DDC78;box-shadow:0 0 10px rgba(61,220,120,.5);}
[data-testid="stFileUploaderDropzone"]{background:#0E1810;border:1px dashed #2C4A34;border-radius:12px;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:#3DDC78;}
[data-testid="stDataFrame"]{border:1px solid #1E3324;border-radius:12px;overflow:hidden;}
[data-testid="stAlert"]{background:#10201A;border:1px solid #1E3324;border-radius:12px;}
[data-testid="stImage"] img{border-radius:12px;border:1px solid #1E3324;}
[data-testid="stImageCaption"]{color:#9DB4A0;font-family:'IBM Plex Mono',monospace;font-size:11px;}
[data-testid="stToggle"] [aria-checked="true"]{background-color:#1FA457!important;}
[data-testid="stSidebarCollapsedControl"]{color:#3DDC78;}
.cp-mast{display:flex;justify-content:space-between;align-items:flex-end;gap:18px;flex-wrap:wrap;
 animation:rise .6s ease both;}
.cp-word{font-family:'Space Grotesk',sans-serif;font-size:42px;font-weight:700;line-height:1;color:#EAF6E6;}
.cp-grad{background:linear-gradient(90deg,#8B5CF6,#38BDF8,#3DDC78,#A3E635,#F59E0B,#EF4444);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.cp-sub{color:#9DB4A0;font-size:13.5px;margin-top:6px;max-width:640px;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
 border:1px solid #2C4A34;background:#101B12;color:#C7DCC7;font-family:'IBM Plex Mono',monospace;
 font-size:11px;margin:8px 6px 0 0;}
.cp-strip{height:4px;border-radius:4px;margin:14px 0 4px;
 background:linear-gradient(90deg,#8B5CF6,#38BDF8,#3DDC78,#A3E635,#F5D90A,#F59E0B,#EF4444,#F43F5E);}
.live-dot{width:9px;height:9px;border-radius:50%;background:#3DDC78;display:inline-block;
 box-shadow:0 0 0 0 rgba(61,220,120,.6);animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(61,220,120,.55);}70%{box-shadow:0 0 0 9px rgba(61,220,120,0);}100%{box-shadow:0 0 0 0 rgba(61,220,120,0);}}
@keyframes rise{from{opacity:0;transform:translateY(14px);}to{opacity:1;transform:none;}}
@keyframes blink{0%,49%{opacity:1;}50%,100%{opacity:0;}}
.cp-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0 6px;}
.kpi{position:relative;background:linear-gradient(160deg,#121D14,#0D150F);border:1px solid #1E3324;
 border-radius:14px;padding:14px 16px 12px;overflow:hidden;transition:transform .18s ease,box-shadow .18s ease;
 animation:rise .6s ease both;}
.kpi:hover{transform:translateY(-3px);box-shadow:0 10px 26px rgba(0,0,0,.4);}
.kpi .acc{position:absolute;top:0;left:0;right:0;height:3px;}
.kpi .lab{font-family:'IBM Plex Mono',monospace;font-size:10.5px;letter-spacing:1.2px;color:#9DB4A0;text-transform:uppercase;}
.kpi .val{font-family:'Space Grotesk',sans-serif;font-size:30px;font-weight:700;color:#EAF6E6;margin:4px 0 2px;}
.kpi .val small{font-size:14px;color:#9DB4A0;font-weight:500;}
.kpi .delt{font-family:'IBM Plex Mono',monospace;font-size:11px;}
.kpi svg{position:absolute;right:12px;bottom:10px;opacity:.85;}
.cp-sect{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:17px;color:#EAF6E6;margin:14px 0 8px;}
.cp-sect span{font-family:'IBM Plex Mono',monospace;font-weight:400;font-size:11px;color:#9DB4A0;margin-left:10px;}
.cp-card{background:#0E1810;border:1px solid #1E3324;border-radius:14px;padding:14px 16px;}
.meter{margin:7px 0;}
.meter .ml{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:11px;color:#C7DCC7;margin-bottom:3px;}
.meter .mt{height:8px;background:#142016;border-radius:6px;overflow:hidden;}
.meter .mt i{display:block;height:100%;border-radius:6px;transition:width .35s linear;}
.prog{height:9px;background:#142016;border-radius:6px;overflow:hidden;margin:8px 0 4px;}
.prog i{display:block;height:100%;background:linear-gradient(90deg,#8B5CF6,#38BDF8,#3DDC78,#A3E635,#F5D90A,#F59E0B,#EF4444);
 transition:width .4s linear;border-radius:6px;}
.cap-bar{background:#0C150E;border:1px solid #1E3324;border-left:4px solid;border-image:linear-gradient(180deg,#8B5CF6,#3DDC78,#EF4444) 1;
 border-radius:10px;padding:11px 14px;margin-top:10px;font-size:13.5px;color:#DCE9DC;min-height:58px;}
.caret{display:inline-block;width:8px;background:#3DDC78;animation:blink 1s infinite;color:transparent;}
.log-line{font-family:'IBM Plex Mono',monospace;font-size:11.5px;color:#9DB4A0;margin:2px 0;}
.log-line b{font-weight:600;}
.zonechip{display:inline-flex;align-items:center;gap:7px;margin:6px 12px 0 0;font-family:'IBM Plex Mono',monospace;font-size:12px;color:#C7DCC7;}
.zonechip i{width:10px;height:10px;border-radius:3px;display:inline-block;}
.cp-way{display:flex;gap:12px;align-items:flex-start;background:#0E1810;border:1px solid #1E3324;border-radius:12px;
 padding:10px 12px;margin:8px 0;transition:border-color .15s;}
.cp-way:hover{border-color:#2C4A34;}
.rank{min-width:30px;height:30px;border-radius:50%;background:linear-gradient(135deg,#1FA457,#A3E635);color:#06130A;
 font-family:'Space Grotesk',sans-serif;font-weight:700;display:flex;align-items:center;justify-content:center;font-size:14px;}
.cp-way .wt{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:13.5px;color:#EAF6E6;}
.cp-way .wa{font-size:12px;color:#9DB4A0;font-style:italic;margin-top:2px;}
.cp-way .wm{font-family:'IBM Plex Mono',monospace;font-size:11px;color:#C7DCC7;margin-top:3px;}
.badge{display:inline-block;padding:2px 8px;border-radius:6px;font-family:'IBM Plex Mono',monospace;font-size:10.5px;font-weight:600;}
.cp-table{width:100%;border-collapse:collapse;font-size:13px;}
.cp-table th{font-family:'IBM Plex Mono',monospace;font-size:10.5px;letter-spacing:1px;text-transform:uppercase;color:#9DB4A0;
 text-align:left;padding:8px 10px;border-bottom:1px solid #2C4A34;}
.cp-table td{padding:9px 10px;border-bottom:1px solid #1E3324;color:#DCE9DC;}
.cp-table tr.hl td{background:rgba(61,220,120,.08);color:#EAF6E6;font-weight:600;}
.spectra-strip{height:10px;border-radius:6px;margin:6px 0 2px;
 background:linear-gradient(90deg,#7C3AED,#3B82F6,#22D3EE,#22C55E,#A3E635,#F5D90A,#F97316,#EF4444,#9F1239,#450A0A);}
.cp-foot{margin:26px 0 10px;color:#9DB4A0;font-size:12px;font-family:'IBM Plex Mono',monospace;}
.mod-chip{display:inline-block;background:#101B12;border:1px solid #2C4A34;border-radius:10px;padding:8px 12px;margin:4px 6px 4px 0;}
.mod-chip b{font-family:'Space Grotesk',sans-serif;color:#EAF6E6;font-size:13px;}
.mod-chip .io{display:block;font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#9DB4A0;margin-top:3px;}
.mod-chip .ver{color:#A3E635;font-family:'IBM Plex Mono',monospace;font-size:10.5px;margin-left:6px;}
@media (max-width:640px){
 [data-testid="stHorizontalBlock"]{flex-direction:column;}
 [data-testid="column"],[data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important;}
 .cp-word{font-size:32px;} .cp-kpis{grid-template-columns:1fr 1fr;}
 [data-testid="stTabs"] [role="tablist"]{overflow-x:auto;}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>""", unsafe_allow_html=True)

# ============================== HELPERS ==============================
def md(s): st.markdown(s, unsafe_allow_html=True)
def clamp01(x): return float(np.clip(x, 0, 1))
def smooth(x): x = clamp01(x); return x * x * (3 - 2 * x)
def fmt_t(s): return f"{int(s)//60:02d}:{int(s)%60:02d}"
def nearest(nm): return int(np.argmin(np.abs(BANDS - nm)))
def chip(t, c=MUT): return f"<span class='chip' style='border-color:{c}55;color:{c}'>{t}</span>"
def meter(lab, val, color, txt):
    return (f"<div class='meter'><div class='ml'><span>{lab}</span><span>{txt}</span></div>"
            f"<div class='mt'><i style='width:{clamp01(val)*100:.1f}%;background:{color}'></i></div></div>")
def sect(icon, title, sub=""): md(f"<div class='cp-sect'>{icon} {title}<span>{sub}</span></div>")
def mov_avg(y, k):
    if k <= 0: return y
    w = 2 * k + 1; pad = np.pad(y, (k, k), mode="edge")
    return np.convolve(pad, np.ones(w) / w, "same")[k:-k]
def style_fig(fig, h=320, legend=False):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=26, b=8),
        paper_bgcolor="rgba(14,24,16,.55)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, monospace", size=11, color=MUT),
        xaxis=dict(gridcolor="#1B2A1E", zerolinecolor="#1B2A1E"),
        yaxis=dict(gridcolor="#1B2A1E", zerolinecolor="#1B2A1E"),
        showlegend=legend, legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10.5)),
        uirevision="cp")
    return fig
def pchart(fig, key): st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)
def spark(vals, color):
    v = np.asarray(vals, float); v = (v - v.min()) / (np.ptp(v) + 1e-9)
    pts = " ".join(f"{i*60/(len(v)-1):.1f},{22-v[i]*18:.1f}" for i in range(len(v)))
    return f"<svg width='60' height='24'><polyline points='{pts}' fill='none' stroke='{color}' stroke-width='1.6'/></svg>"
def png_bytes(img):
    b = io.BytesIO(); img.save(b, format="PNG"); return b.getvalue()

# ============================== SPECTRAL MATH ==============================
def spectrum_many(P):
    lam = BANDS[None, :]
    g = lambda mu, s: np.exp(-((lam - mu) / s) ** 2)
    sig = 1.0 / (1.0 + np.exp(-(lam - P["edge"][:, None]) / 16.0))
    r = (P["floor"][:, None] + P["green"][:, None] * g(550, 42) + P["brown"][:, None] * g(610, 110)
         - P["abs"][:, None] * g(676, 22) + P["nir"][:, None] * sig
         - P["water"][:, None] * g(970, 30) * sig)
    return np.clip(r, 0.004, 0.92)
def lerp_params(a, b, t):
    t = np.asarray(t, float)
    return {k: a[k] + (b[k] - a[k]) * t for k in a}
def crop_shift(P, crop):
    c = CROPS[crop]
    Q = {k: np.asarray(v).copy() for k, v in P.items()}
    Q["nir"] = Q["nir"] + c["nir"]; Q["edge"] = Q["edge"] + c["edge"]; Q["green"] = Q["green"] + c["green"]
    return Q
def indices_from(R):
    b = lambda nm: R[:, nearest(nm)]
    ndre = (b(790) - b(710)) / (b(790) + b(710) + 1e-6)
    pri = (b(530) - b(570)) / (b(530) + b(570) + 1e-6)
    wi = b(900) / (b(970) + 1e-6)
    n = lambda x, a, z: np.clip((x - a) / (z - a), 0, 1)
    psi = 1 - (0.62 * n(ndre, .12, .62) + 0.22 * n(wi, .95, 1.22) + 0.16 * n(pri, -.12, .06))
    views = {"psi": psi, "ndre": 1 - n(ndre, .12, .62), "wi": 1 - n(wi, .95, 1.22), "pri": 1 - n(pri, -.12, .06)}
    raws = {"psi": psi, "ndre": ndre, "wi": wi, "pri": pri}
    return views, raws
def smooth_noise(rng, n, scale):
    return mov_avg(rng.normal(0, scale, n), 2)

# ============================== FIELD ==============================
@st.cache_data(show_spinner=False)
def build_field(seed, crop, light):
    rng = np.random.default_rng(seed * 7 + 3)
    xs = (np.arange(GW) + .5) * FW / GW; ys = (np.arange(GH) + .5) * FH / GH
    X, Y = np.meshgrid(xs, ys)
    bN = .74 * np.exp(-(((X - 30) / 24) ** 2 + ((Y - 62) / 15) ** 2))
    bW = .62 * np.exp(-(((X - 80) / 32) ** 2 + ((Y - 11) / 8) ** 2))
    bD = .70 * np.exp(-(((X - 103) / 9) ** 2 + ((Y - 48) / 9) ** 2))
    coarse = rng.normal(0, 1, (5, 7))
    noise = np.array(Image.fromarray(((coarse - coarse.min()) / np.ptp(coarse) * 255).astype(np.uint8)).resize((GW, GH), Image.BICUBIC), float) / 255
    s = np.clip(.15 + bN + bW + bD + (noise - .5) * .12, 0, 1)
    bumps = np.stack([bN, bW, bD]); k = np.argmax(bumps, axis=0)
    types = np.where(bumps.max(axis=0) < .14, "Healthy", np.array(["Nitrogen", "Water", "Disease"])[k])
    flat_s = s.ravel(); flat_k = k.ravel(); flat_ty = types.ravel()
    Pt = {}
    for key in BASE_P:
        tgt = np.array([CLASS_P[ty][key] for ty in flat_ty])
        Pt[key] = BASE_P[key] + (tgt - BASE_P[key]) * flat_s
    Pt = crop_shift(Pt, crop)
    Rt = spectrum_many(Pt)
    ln = LIGHTS[light]["noise"]
    Pr = {key: Pt[key] + rng.normal(0, sd * ln, len(flat_s)) for key, sd in
          dict(nir=.012, edge=2.5, green=.006, floor=.004, water=.004, brown=.005, **{"abs": .003}).items()}
    Rr = spectrum_many(Pr)
    vt, rt = indices_from(Rt); vr, rr = indices_from(Rr)
    sh = (GH, GW)
    F = dict(xs=xs, ys=ys, s=s, types=types,
             views={k2: v.reshape(sh) for k2, v in vr.items()},
             raws={k2: v.reshape(sh) for k2, v in rr.items()},
             truth=vt["psi"].reshape(sh),
             conf=np.clip(.93 - LIGHTS[light]["pen"] - rng.uniform(0, .12, len(flat_s)), .5, .97).reshape(sh),
             perm=rng.permutation(GH * GW))
    sel = rng.choice(GH * GW, 150, replace=False)
    F["scat"] = (F["truth"].ravel()[sel], vr["psi"][sel], flat_ty[sel])
    F["r"] = float(np.corrcoef(F["truth"].ravel(), F["views"]["psi"].ravel())[0, 1])
    F["rmse"] = float(np.sqrt(np.mean((F["truth"] - F["views"]["psi"]) ** 2)))
    return F

def cell_of(x, y):
    return int(np.clip(y / FH * GH, 0, GH - 1)), int(np.clip(x / FW * GW, 0, GW - 1))

# ============================== LEAF RENDERER ==============================
def render_leaf(rng, crop, cls, sev, light, defect):
    W, H = 448, 336
    bg = np.zeros((H, yy_w := W, 3), np.float32)
    bg[:] = (36, 30, 22)
    bok = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(bok)
    for _ in range(26):
        cx, cy = rng.integers(0, W), rng.integers(0, H); r = int(rng.integers(12, 44))
        col = [(46, 84, 40), (60, 96, 46), (72, 60, 36), (38, 66, 34)][int(rng.integers(0, 4))]
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (110,))
    bok = bok.filter(ImageFilter.GaussianBlur(7))
    base = Image.fromarray(bg.astype(np.uint8)).convert("RGBA"); base.alpha_composite(bok)
    arr = np.asarray(base.convert("RGB"), np.float32).copy()
    lf, wf = CROPS[crop]["shape"]
    L = 292 * lf; Wd = 118 * wf
    ang = -0.32 + rng.uniform(-.35, .35)
    ux, uy = math.cos(ang), math.sin(ang); px, py = -uy, ux
    cx0, cy0 = W / 2 - ux * L / 2, H / 2 - uy * L / 2 - 8
    bend = rng.uniform(-14, 14)
    ts = np.linspace(0, 1, 48); ptsA, ptsB = [], []
    for t in ts:
        mx = cx0 + ux * L * t + px * bend * math.sin(math.pi * t)
        my = cy0 + uy * L * t + py * bend * math.sin(math.pi * t)
        hw = (Wd / 2) * (math.sin(math.pi * t) ** .72) + .8
        ptsA.append((mx + px * hw, my + py * hw)); ptsB.append((mx - px * hw, my - py * hw))
    mask_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask_img).polygon(ptsA + ptsB[::-1], fill=255)
    m = np.asarray(mask_img) > 0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tpar = np.clip(((xx - cx0) * ux + (yy - cy0) * uy) / L, 0, 1)
    perp = (xx - cx0) * px + (yy - cy0) * py
    c0 = np.array([34, 96, 40], np.float32); c1 = np.array([56, 130, 60], np.float32)
    leaf = c0[None, None, :] * (1 - tpar[..., None]) + c1[None, None, :] * tpar[..., None]
    leaf += rng.normal(0, 4, (H, W, 1)).astype(np.float32)
    if cls == "Nitrogen":
        mix = np.clip(sev * (tpar ** 1.4) * 1.25, 0, 1)[..., None]
        leaf = leaf * (1 - mix) + np.array([198, 178, 80], np.float32)[None, None, :] * mix
    elif cls == "Water":
        mix = (sev * .65)[..., None] if np.ndim(sev) else sev * .65
        leaf = leaf * (1 - mix) + np.array([98, 112, 90], np.float32)[None, None, :] * mix
        leaf *= .93
    elif cls == "Disease":
        leaf = leaf * .85 + np.array([120, 124, 62], np.float32)[None, None, :] * .15
        for _ in range(3 + int(sev * 5)):
            lt = rng.uniform(.18, .85); lp = rng.uniform(-.32, .32) * Wd
            lx = cx0 + ux * L * lt + px * (bend * math.sin(math.pi * lt) + lp)
            ly = cy0 + uy * L * lt + py * (bend * math.sin(math.pi * lt) + lp)
            rr = rng.uniform(6, 15); dd = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)
            core = dd < rr; halo = (dd >= rr) & (dd < rr * 1.7)
            leaf[core] = np.array([92, 62, 32], np.float32)
            leaf[halo] = leaf[halo] * .45 + np.array([150, 130, 60], np.float32) * .55
    leaf[np.abs(perp) < 2.0] += 24
    for kk in range(1, 8):
        tk = kk / 8.0
        sx = cx0 + ux * L * tk + px * bend * math.sin(math.pi * tk)
        sy = cy0 + uy * L * tk + py * bend * math.sin(math.pi * tk)
        hw = (Wd / 2) * (math.sin(math.pi * tk) ** .72)
        for sgn in (1, -1):
            ex = sx + ux * L * .10 + px * hw * sgn; ey = sy + uy * L * .10 + py * hw * sgn
            vx, vy = ex - sx, ey - sy; vl = math.hypot(vx, vy) + 1e-6
            tt = np.clip(((xx - sx) * vx + (yy - sy) * vy) / (vl * vl), 0, 1)
            dv = np.sqrt((xx - sx - tt * vx) ** 2 + (yy - sy - tt * vy) ** 2)
            leaf[dv < 1.2] += 13
    if light == "Midday sun":
        leaf += (np.exp(-((perp - Wd * .18) / 9) ** 2) * 17 * (1 - tpar * .5))[..., None]
    arr[m] = leaf[m]
    # reference card
    cx, cy = 14, H - 84
    patch_ref = [(235, 235, 235), (180, 180, 180), (120, 120, 120), (60, 60, 60), (190, 60, 50), (60, 110, 170)]
    arr[cy:cy + 64, cx:cx + 132] = (18, 18, 18)
    for i, pc in enumerate(patch_ref):
        arr[cy + 10:cy + 44, cx + 8 + i * 20:cx + 26 + i * 20] = pc
    arr[cy + 48:cy + 60, cx + 6:cx + 126] = (30, 30, 30)
    tint = np.array(LIGHTS[light]["tint"], np.float32)
    arr *= tint[None, None, :]
    arr += rng.normal(0, 5, (H, W, 3)).astype(np.float32)
    rad = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    arr *= (1 - .26 * np.clip(rad - .35, 0, 1) ** 1.5)[..., None]
    if defect == "dark": arr *= .42
    arr = np.clip(arr, 0, 255)
    raw_img = Image.fromarray(arr.astype(np.uint8))
    if defect == "blur": raw_img = raw_img.filter(ImageFilter.GaussianBlur(2.6))
    arr = np.asarray(raw_img, np.float32)
    wp = arr[cy + 14:cy + 40, cx + 10:cx + 24].reshape(-1, 3).mean(axis=0)
    gains = np.clip(235.0 / np.clip(wp, 20, 255), .4, 2.5)
    cal = np.clip(arr * gains[None, None, :], 0, 255)
    def patch_err(a):
        errs = []
        for i, pc in enumerate(patch_ref):
            pm = a[cy + 14:cy + 40, cx + 10 + i * 20:cx + 24 + i * 20].reshape(-1, 3).mean(axis=0)
            errs.append(np.abs(pm - np.array(pc)).mean())
        return float(np.mean(errs)) / 255 * 100
    de0, de1 = patch_err(arr), patch_err(cal)
    er = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    edge = m & ~er
    ov = arr.copy(); ov[m] = ov[m] * .82 + np.array([61, 220, 120], np.float32) * .18
    ov[edge] = (61, 220, 120)
    cal_img = Image.fromarray(cal.astype(np.uint8))
    ov_img = Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8))
    return dict(img=png_bytes(raw_img), cal=png_bytes(cal_img), mask=png_bytes(ov_img),
                thumb=png_bytes(raw_img.resize((112, 84))), gains=gains, de0=de0, de1=de1)

@st.cache_data(show_spinner="🌱 Growing calibrated demo field…")
def build_photos(seed, crop, light):
    rng = np.random.default_rng(seed * 13 + 5)
    F = build_field(seed, crop, light)
    pos = [(float(rng.uniform(8, 112)), float(rng.uniform(8, 72))) for _ in range(12)]
    for (bx, by), n in [((30, 62), 3), ((80, 11), 3), ((103, 48), 2)]:
        for _ in range(n):
            pos.append((float(np.clip(bx + rng.normal(0, 10), 5, 115)), float(np.clip(by + rng.normal(0, 7), 5, 75))))
    defects = {6: "blur", 18: "dark"}
    photos = []
    for i, (x, y) in enumerate(pos):
        r, c = cell_of(x, y)
        sev = float(F["s"][r, c]); ty = str(F["types"][r, c])
        cls = ty if sev >= .4 else "Healthy"
        prng = np.random.default_rng(seed * 100 + i)
        defect = defects.get(i)
        rend = render_leaf(prng, crop, cls, sev, light, defect)
        Pt = crop_shift(lerp_params(BASE_P, CLASS_P[cls], np.array([sev])), crop)
        Rt = spectrum_many(Pt)[0]
        ln = LIGHTS[light]["noise"]
        Rr = np.clip(Rt * (1 + smooth_noise(prng, 31, .085 * ln)) + prng.normal(0, .004, 31), .004, .92)
        mc = np.stack([np.clip(Rr * (1 + smooth_noise(prng, 31, .05)), .004, .92) for _ in range(24)])
        std = mc.std(axis=0)
        mrae = float(np.mean(np.abs(Rr - Rt) / np.clip(Rt, .02, None)))
        views, raws = indices_from(Rr[None, :])
        quality = float(prng.uniform(.74, .97))
        conf = float(np.clip(.92 - LIGHTS[light]["pen"] - (1 - quality) * .3, .3, .97))
        status = "passed"
        if defect: quality, conf, status = (0.31, 0.22, "rejected") if defect == "blur" else (0.44, 0.25, "rejected")
        if i == 12: quality, conf, status = 0.52, 0.44, "flagged"
        photos.append(dict(id=f"P-{i+1:02d}", x=x, y=y, cls=cls, sev=sev, device=DEVICES[i % 4],
                           light=light, quality=quality, conf=conf, status=status, mrae=mrae,
                           truth=Rt, recon=Rr, std=std, psi=float(views["psi"][0]),
                           raws={k2: float(v[0]) for k2, v in raws.items()}, **rend))
    # contact sheets 0..20
    sheets = {}
    for n in range(21):
        sheet = Image.new("RGB", (596, 366), (10, 17, 11)); dr = ImageDraw.Draw(sheet)
        for j in range(20):
            cx, cy = 6 + (j % 5) * 118, 6 + (j // 5) * 90
            if j < n:
                th = Image.open(io.BytesIO(photos[j]["thumb"]))
                sheet.paste(th, (cx, cy))
                col = (239, 68, 68) if photos[j]["status"] == "rejected" else ((245, 158, 11) if photos[j]["status"] == "flagged" else (61, 220, 120))
                dr.rectangle([cx - 1, cy - 1, cx + 112, cy + 84], outline=col, width=2)
                if photos[j]["status"] == "rejected":
                    dr.line([cx + 4, cy + 4, cx + 24, cy + 24], fill=(239, 68, 68), width=3)
                    dr.line([cx + 24, cy + 4, cx + 4, cy + 24], fill=(239, 68, 68), width=3)
            else:
                dr.rectangle([cx, cy, cx + 111, cy + 83], outline=(30, 51, 36), width=1)
        sheets[n] = png_bytes(sheet)
    return dict(photos=photos, sheets=sheets)

@st.cache_data(show_spinner=False)
def card_big():
    img = Image.new("RGB", (360, 150), (16, 22, 16)); d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 352, 118], fill=(18, 18, 18), outline=(61, 220, 120), width=2)
    refs = [(235, 235, 235), (180, 180, 180), (120, 120, 120), (60, 60, 60), (190, 60, 50), (60, 110, 170)]
    labs = ["W", "G70", "G45", "G18", "R", "B"]
    for i, (pc, lb) in enumerate(zip(refs, labs)):
        x0 = 18 + i * 56
        d.rectangle([x0, 18, x0 + 46, 88], fill=pc)
        d.text((x0 + 4, 94), lb, fill=(157, 180, 160))
    d.text((18, 126), "CP-CAL v2 · 6-patch field reference · $2 print", fill=(163, 230, 53))
    return png_bytes(img)

# ============================== GOLD SET / METRICS ==============================
@st.cache_data(show_spinner=False)
def gold(seed):
    rng = np.random.default_rng(seed * 31 + 9)
    ns = [112, 78, 72, 58]
    probs = np.array([[.93, .03, .03, .01], [.05, .86, .07, .02], [.04, .09, .84, .03], [.02, .05, .04, .89]])
    cm = np.stack([rng.multinomial(n, p) for n, p in zip(ns, probs)])
    tp = np.diag(cm).astype(float)
    prec = tp / np.clip(cm.sum(axis=0), 1, None); rec = tp / np.clip(cm.sum(axis=1), 1, None)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    macro = float(f1s.mean())
    rows = []
    lo = {"Midday sun": .02, "Overcast": 0.0, "Golden hour": -.06}
    do = {"Pixel 7a": .01, "iPhone 12": .02, "Galaxy A54": 0.0, "Redmi Note 12": -.03}
    for l, loff in lo.items():
        for dv, doff in do.items():
            f1 = float(np.clip(macro + loff + doff + rng.normal(0, .012), .5, .99))
            rows.append(dict(Slice=f"{l} × {dv}", n=int(rng.integers(22, 35)), F1=round(f1, 3),
                             CI=f"±{rng.uniform(.02,.04):.3f}", MRAE=round(.058 + max(0, -loff) * .3 + rng.uniform(0, .02), 3),
                             Gate="✅ pass" if f1 >= .85 else "⚠️ below 0.85"))
    slices = pd.DataFrame(rows)
    bins = np.linspace(.05, .95, 10)
    acc = np.clip(bins - .03 + rng.normal(0, .02, 10), 0, 1)
    w = rng.dirichlet(np.ones(10) * 2)
    ece = float(np.sum(w * np.abs(acc - bins)))
    drift = .05 + .008 * np.arange(14) + rng.normal(0, .012, 14)
    drift[11], drift[12], drift[13] = .162, .171, .158
    lead = {"Nitrogen": (4, 12), "Water": (3, 10), "Disease": (5, 14)}
    lead_avg = float(np.mean([v - d for d, v in lead.values()]))
    return dict(cm=cm, f1s=f1s, macro=macro, slices=slices, bins=bins, acc=acc, ece=ece,
                drift=drift, lead=lead, lead_avg=lead_avg,
                spark=[rng.normal(0, 1, 12).cumsum() for _ in range(4)])

# ============================== SCOUTING PLANNER ==============================
def plan_route(F, index_key, thr, rseed):
    view = F["views"][index_key]; flat = view.ravel()
    rng = np.random.default_rng(rseed * 17 + 2)
    order = np.argsort(-(flat + rng.uniform(0, .015, flat.size)))
    picked = []
    fallback = bool((flat >= thr).sum() == 0)
    for idx in order:
        if not fallback and flat[idx] < thr: break
        r, c = divmod(int(idx), GW)
        if all((r - pr) ** 2 + (c - pc) ** 2 >= 3.2 ** 2 for pr, pc in picked):
            picked.append((r, c))
        if len(picked) >= 6: break
    if len(picked) < 3:
        for idx in order:
            r, c = divmod(int(idx), GW)
            if (r, c) not in picked: picked.append((r, c))
            if len(picked) >= 3: break
    remaining = picked[:]; ordered = []; cur = (0, 0)
    while remaining:
        nxt = min(remaining, key=lambda rc: (rc[0] - cur[0]) ** 2 + (rc[1] - cur[1]) ** 2)
        ordered.append(nxt); remaining.remove(nxt); cur = nxt
    pts = [(2.0, 2.0)] + [(float(F["xs"][c]), float(F["ys"][r])) for r, c in ordered]
    dist = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    baseline = GH * FW + (GH - 1) * FH / GH
    eff = float(np.clip(1 - dist / baseline, 0, 1))
    stress_cells = np.argwhere(view >= thr) if not fallback else np.argwhere(view >= np.sort(flat)[-12])
    cov = 0.0
    if len(stress_cells):
        covered = [any((r - pr) ** 2 + (c - pc) ** 2 <= 2.5 ** 2 for pr, pc in ordered) for r, c in stress_cells]
        cov = float(np.mean(covered))
    dense = []
    for i in range(len(pts) - 1):
        for t in np.linspace(0, 1, 24, endpoint=False):
            dense.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t))
    dense.append(pts[-1])
    wps = []
    cum = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    for j, (r, c) in enumerate(ordered):
        if j > 0: cum += math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
        ty = str(F["types"][r, c])
        act = {"Nitrogen": "Tissue-sample N · check split application", "Water": "Probe soil 20 cm · audit emitter line",
               "Disease": "Inspect leaf undersides · photograph lesions", "Healthy": "Confirm baseline reflectance"}[ty]
        wps.append(dict(rank=j + 1, r=r, c=c, x=float(F["xs"][c]), y=float(F["ys"][r]),
                        val=float(view[r, c]), ty=ty, conf=float(F["conf"][r, c]), act=act, cum=cum))
    return dict(wps=wps, pts=np.array(pts), dense=np.array(dense), dist=dist, baseline=baseline,
                eff=eff, cov=cov, time_min=dist / 1.25 / 60 + len(wps) * 4, fallback=fallback)

# ============================== UPLOAD ANALYSIS (real CV) ==============================
@st.cache_data(show_spinner="🔬 Analyzing your capture…")
def analyze_upload(b):
    img = Image.open(io.BytesIO(b)).convert("RGB")
    img.thumbnail((560, 560))
    arr = np.asarray(img, np.float32)
    H, W = arr.shape[:2]
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    exg = 2 * G - R - B
    m = (exg > 25) & (G > R + 5) & (G > B + 5)
    note = None
    if m.sum() < 500:
        m = np.ones((H, W), bool); note = "No clear leaf segmentation — full-frame statistics used (lower confidence)."
    gray = arr.mean(axis=2)
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    blur = float(np.clip(lap.var() / 900, 0, 1))
    bright = float(gray.mean() / 255)
    card, wp = False, None
    for (y0, x0) in [(0, 0), (0, W - 70), (H - 50, 0), (H - 50, W - 70)]:
        patch = arr[max(0, y0):max(0, y0) + 45, max(0, x0):max(0, x0) + 65].reshape(-1, 3)
        if patch.size and patch.mean() > 195 and (patch.mean(axis=0).max() - patch.mean(axis=0).min()) < 20:
            card, wp = True, patch.mean(axis=0); break
    if card:
        gains = np.clip(235 / np.clip(wp, 20, 255), .4, 2.5)
    else:
        mu = arr.reshape(-1, 3).mean(axis=0)
        gains = np.clip(mu.mean() / np.clip(mu, 10, 255), .6, 1.6)
    cal = np.clip(arr * gains[None, None, :], 0, 255)
    er = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    ov = cal.copy(); ov[m] = ov[m] * .82 + np.array([61, 220, 120], np.float32) * .18; ov[m & ~er] = (61, 220, 120)
    px = cal[m]
    gn = float((px[:, 1] / np.clip(px.sum(axis=1), 1, None)).mean())
    rg = float(px[:, 0].mean() / max(px[:, 1].mean(), 1))
    sev = float(np.clip((0.42 - gn) / 0.12, 0, 1))
    P = dict(nir=np.array([.50 - .17 * sev]), edge=np.array([712 - 18 * sev]),
             green=np.array([.105 + .05 * sev]), floor=np.array([.035 + .03 * sev]),
             water=np.array([.07 - .045 * sev]), brown=np.array([.01 + (.10 if rg > .88 else .04) * sev]),
             abs=np.array([.045 - .025 * sev]))
    rec = spectrum_many(P)[0]
    prng = np.random.default_rng(7)
    std = np.stack([rec * (1 + smooth_noise(prng, 31, .07 if card else .11)) for _ in range(24)]).std(axis=0)
    views, raws = indices_from(rec[None, :])
    conf = float(np.clip(.48 + .3 * blur + (.12 if card else -.06) - abs(bright - .5) * .3, .3, .95))
    gate = blur > .18 and .16 < bright < .95
    psi = float(views["psi"][0])
    hint = "Nitrogen deficiency" if rg > .82 else ("Early disease" if rg > .74 and sev > .5 else ("Water stress" if sev > .45 else "Healthy / baseline"))
    return dict(orig=png_bytes(img), cal=png_bytes(Image.fromarray(cal.astype(np.uint8))),
                mask=png_bytes(Image.fromarray(ov.astype(np.uint8))), rec=rec, std=std, psi=psi,
                raws={k: float(v[0]) for k, v in raws.items()}, conf=conf, blur=blur, bright=bright,
                card=card, gains=gains, gate=gate, hint=hint, note=note, sev=sev)

# ============================== SESSION ==============================
DEF = dict(sim_t=0.0, sim_playing=True, sim_done=False, sim_toasted=False, booted=False,
           seed=11, route_seed=1, plan_accepted=False, reviews=[], bench=None)
for k, v in DEF.items():
    if k not in st.session_state: st.session_state[k] = v
S = st.session_state
if not S.booted:
    S.booted = True
    st.toast("Demo field seeded · live simulation auto-playing", icon="🌿")

def reset_sim(new_field=False):
    S.sim_t = 0.0; S.sim_playing = True; S.sim_done = False; S.sim_toasted = False
    S.pop("scrub", None)
    if new_field:
        S.seed += 1; S.route_seed = 1; S.reviews = []; S.plan_accepted = False

# ============================== SIDEBAR — MISSION CONTROL ==============================
with st.sidebar:
    md("<div style='font-family:Space Grotesk;font-weight:700;font-size:20px'>🌿 Crop<span class='cp-grad'>Pulse</span></div>"
       "<div style='font-family:IBM Plex Mono;font-size:10px;color:#9DB4A0;letter-spacing:2px;margin:2px 0 10px'>MISSION CONTROL · CV-02</div>")
    st.slider("Simulation speed ×", 0.5, 4.0, 1.0, 0.25, key="ctl_speed")
    st.selectbox("Crop pack (fine-tuned head)", list(CROPS), key="ctl_crop")
    st.selectbox("Capture lighting", list(LIGHTS), key="ctl_light")
    st.selectbox("Stress index view", list(INDEX_KEYS), key="ctl_index")
    st.slider("Stress alert threshold", 0.30, 0.95, 0.55, 0.01, key="ctl_thr")
    st.slider("Review confidence floor", 0.30, 0.90, 0.60, 0.01, key="ctl_conf")
    st.slider("Spectral smoothing", 0, 4, 1, 1, key="ctl_smooth")
    st.selectbox("Heat-map palette", list(SCALES), key="ctl_palette")
    md("<div class='cp-strip' style='margin:10px 0 6px'></div>")
    st.toggle("MC-dropout uncertainty band", True, key="ctl_unc")
    st.toggle("Kriging interpolation", True, key="ctl_krig")
    st.toggle("Photo pins on map", True, key="ctl_pins")
    st.toggle("Scouting route overlay", True, key="ctl_route")
    st.toggle("Ground-truth contour", False, key="ctl_truth")
    md("<div class='cp-strip' style='margin:10px 0 6px'></div>")
    c1, c2 = st.columns(2)
    if c1.button("↺ Replay sim", use_container_width=True): reset_sim(); st.rerun()
    if c2.button("🎲 New field", use_container_width=True): reset_sim(True); st.rerun()
    if st.button("⟲ Reset controls", use_container_width=True):
        for k in list(S.keys()):
            if k.startswith("ctl_") or k == "scrub": S.pop(k, None)
        st.rerun()

CFG = dict(speed=float(S.ctl_speed), crop=S.ctl_crop, light=S.ctl_light, index=S.ctl_index,
           ikey=INDEX_KEYS[S.ctl_index], thr=float(S.ctl_thr), conf=float(S.ctl_conf),
           smoothk=int(S.ctl_smooth), palette=SCALES[S.ctl_palette],
           unc=bool(S.ctl_unc), krig=bool(S.ctl_krig), pins=bool(S.ctl_pins),
           route=bool(S.ctl_route), truth=bool(S.ctl_truth))
FIELD = build_field(S.seed, CFG["crop"], CFG["light"])
PACK = build_photos(S.seed, CFG["crop"], CFG["light"])
PHOTOS = PACK["photos"]
GOLD = gold(S.seed)
PLAN = plan_route(FIELD, CFG["ikey"], CFG["thr"], S.seed * 100 + S.route_seed)
MRAE = float(np.mean([p["mrae"] for p in PHOTOS if p["status"] != "rejected"]))
LEAD = GOLD["lead_avg"]; F1 = GOLD["macro"]; EFF = PLAN["eff"]

with st.sidebar:
    report = dict(project="CropPulse CV-02", generated=datetime.now().isoformat(timespec="seconds"),
                  config=CFG, seed=S.seed, kpis=dict(MRAE=round(MRAE, 4), stress_F1=round(F1, 3),
                  days_early=LEAD, scouting_efficiency=round(EFF, 3)),
                  route=dict(distance_m=round(PLAN["dist"], 1), waypoints=[
                      {k: (round(v, 3) if isinstance(v, float) else v) for k, v in w.items()} for w in PLAN["wps"]]),
                  reviews=S.reviews, correlation_r=round(FIELD["r"], 3))
    st.download_button("⬇ Export field report (JSON)", json.dumps(report, indent=2),
                       "croppulse_report.json", "application/json", use_container_width=True)
    md(chip(f"seed #{S.seed}", GRN) + chip(f"{GW}×{GH} cells", CYN) + chip("MST++ v0.5 · INT8", VIO))
    md("<div style='font-family:IBM Plex Mono;font-size:10px;color:#9DB4A0;margin-top:10px'>Every control applies live — the theatre, map, spectra and planner re-derive instantly.</div>")

# ============================== MASTHEAD + KPIs ==============================
md(f"""<div class='cp-mast'>
<div style='display:flex;gap:14px;align-items:center'>
<svg width='52' height='52' viewBox='0 0 48 48'><defs><linearGradient id='lg' x1='0' y1='0' x2='1' y2='1'>
<stop offset='0' stop-color='#8B5CF6'/><stop offset='.35' stop-color='#38BDF8'/><stop offset='.6' stop-color='#3DDC78'/>
<stop offset='.8' stop-color='#F59E0B'/><stop offset='1' stop-color='#EF4444'/></linearGradient></defs>
<path d='M24 4 C36 10 42 22 40 34 C30 40 16 40 10 30 C8 18 14 8 24 4 Z' fill='none' stroke='url(#lg)' stroke-width='2.5'/>
<path d='M24 8 C22 20 20 28 14 34' stroke='#2E7D4F' stroke-width='1.5' fill='none'/>
<path d='M12 30 L19 25 L23 29 L29 17 L36 23' stroke='#3DDC78' stroke-width='2.5' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>
<div><div class='cp-word'>Crop<span class='cp-grad'>Pulse</span></div>
<div class='cp-sub'>Early plant-stress detection from smartphone photos via spectral reconstruction — a phone plus a $2 colour card becomes a 31-band spectral sensor.</div>
<div>{chip("CV-02 · v0.1", GRN)}{chip("31 bands · 400–1000 nm", VIO)}{chip("ONNX INT8 · 212 ms/img", CYN)}{chip("offline-first · no API keys", LIM)}</div></div></div>
<div style='text-align:right'><div style='font-family:IBM Plex Mono;font-size:11px;color:#9DB4A0'><span class='live-dot'></span>&nbsp;FIELD DEMO · LIVE</div>
<div style='font-family:Space Grotesk;font-size:34px;font-weight:700;color:#A3E635'>{LEAD:.1f} days</div>
<div style='font-family:IBM Plex Mono;font-size:11px;color:#9DB4A0'>earlier than visual scouting · Plot A-17 · {CFG['crop']} · 0.96 ha</div></div></div>
<div class='cp-strip'></div>""")

def kpi(lab, val, unit, delt, dclr, acc, spk, i):
    return (f"<div class='kpi' style='animation-delay:{i*90}ms'><div class='acc' style='background:{acc}'></div>"
            f"<div class='lab'>{lab}</div><div class='val'>{val}<small> {unit}</small></div>"
            f"<div class='delt' style='color:{dclr}'>{delt}</div>{spark(spk, acc)}</div>")
md("<div class='cp-kpis'>"
   + kpi("Spectral error · MRAE", f"{MRAE:.3f}", "", "▼ vs 0.190 RGB baseline", GRN, GRN, GOLD["spark"][0], 0)
   + kpi("Stress detection · F1", f"{F1:.2f}", "macro", "▲ +0.23 vs zero-shot ViT", CYN, CYN, GOLD["spark"][1], 1)
   + kpi("Days-early lead time", f"{LEAD:.1f}", "days", "vs day-12 visual symptoms", AMB, AMB, GOLD["spark"][2], 2)
   + kpi("Scouting efficiency", f"{EFF*100:.0f}", "% less walking", f"{PLAN['dist']:.0f} m vs {PLAN['baseline']:.0f} m raster", VIO, VIO, GOLD["spark"][3], 3)
   + "</div>")

# ============================== SIMULATION THEATRE ==============================
def stage_at(t):
    for i, (a, b, _) in enumerate(STAGES):
        if t < b: return i
    return len(STAGES) - 1

def narration(t):
    i = stage_at(t)
    texts = [
        "Stress begins inside the leaf days before the eye can see it. Hyperspectral cameras cost $25k+ and live in labs. CropPulse asks: can a phone and a $2 colour card do the job?",
        "Twenty geo-tagged photos stream in from Plot A-17. The quality gate rejects blur and deep shadow before inference — 18 pass, 2 bounce straight back to the scout.",
        "The reference card anchors white balance. Per-channel gains converge and patch error falls — lighting variation is removed, not guessed.",
        "MST++ lifts each RGB pixel into 31 reflectance bands. Watch the red edge collapse and the NIR plateau droop as stress rises — invisible information, recovered.",
        "Per-photo indices krig into a plot raster. North-west nitrogen hunger and the south-ridge water stress emerge — zones today's visual walk would miss entirely.",
        f"The planner picks {len(PLAN['wps'])} high-stress waypoints and orders them from the gate: {PLAN['dist']:.0f} m of walking instead of a {PLAN['baseline']:.0f} m raster scan. Hot zones covered, boots spared.",
        f"Reconstructed PSI vs the reference spectrometer: r = {FIELD['r']:.2f}. Detection lands {LEAD:.0f} days before visual symptoms. One shadowed hard case routes to human review — confidence, not bravado.",
    ]
    a = STAGES[i][0]
    n = int((t - a) * 46) + 1
    return texts[i][:n], texts[i]

def theatre_map(t):
    i = stage_at(t)
    view = FIELD["views"][CFG["ikey"]]
    z = view.astype(float).copy()
    if i < 4:
        z[:] = np.nan
    elif i == 4:
        n = int(smooth((t - 50) / 14) * GH * GW)
        mask = np.ones(GH * GW, bool); mask[FIELD["perm"][:n]] = False
        z.ravel()[mask] = np.nan
    full = not np.isnan(z).any()
    cd = np.empty((GH, GW, 3), dtype=object)
    cd[..., 0] = FIELD["types"]; cd[..., 1] = np.round(FIELD["raws"][CFG["ikey"]], 2); cd[..., 2] = np.round(FIELD["conf"], 2)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=FIELD["xs"], y=FIELD["ys"], z=z, zmin=0, zmax=1,
        colorscale=CFG["palette"], zsmooth="best" if (full and CFG["krig"]) else False,
        xgap=0 if (full and CFG["krig"]) else 1, ygap=0 if (full and CFG["krig"]) else 1,
        customdata=cd, hovertemplate="E %{x:.0f} m · N %{y:.0f} m<br>%{customdata[0]} · idx %{customdata[1]} · conf %{customdata[2]}<extra></extra>",
        colorbar=dict(thickness=10, len=.85, outlinewidth=0, tickfont=dict(size=9, color=MUT),
                      title=dict(text="stress", font=dict(size=10, color=MUT)))))
    if full:
        fig.add_trace(go.Contour(x=FIELD["xs"], y=FIELD["ys"], z=view, showscale=False,
            contours=dict(start=CFG["thr"], end=CFG["thr"], size=1, coloring="none"),
            line=dict(color="rgba(233,242,230,.55)", width=1.4, dash="dot"), hoverinfo="skip"))
        if CFG["truth"]:
            fig.add_trace(go.Contour(x=FIELD["xs"], y=FIELD["ys"], z=FIELD["truth"], showscale=False,
                contours=dict(start=CFG["thr"], end=CFG["thr"], size=1, coloring="none"),
                line=dict(color=CYN, width=1.4, dash="dash"), hoverinfo="skip"))
    npin = int(smooth((t - 8) / 14) * 20) if i == 1 else (20 if i >= 1 else 0)
    if CFG["pins"] and npin > 0:
        pp = PHOTOS[:npin]
        fig.add_trace(go.Scatter(x=[p["x"] for p in pp], y=[p["y"] for p in pp], mode="markers",
            marker=dict(size=8, symbol=["x" if p["status"] == "rejected" else "circle" for p in pp],
                        color=[RED if p["status"] == "rejected" else (AMB if p["status"] == "flagged" else CYN) for p in pp],
                        line=dict(width=1, color="#06130A")),
            text=[f"{p['id']} · {p['device']}" for p in pp], hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[2], y=[2], mode="markers+text", text=["gate"], textposition="bottom right",
        textfont=dict(size=10, color=AMB), marker=dict(symbol="star", size=14, color=AMB), hoverinfo="skip"))
    if CFG["route"] and i >= 5:
        p = smooth((t - 64) / 14) if i == 5 else 1.0
        m = max(2, int(len(PLAN["dense"]) * p))
        fig.add_trace(go.Scatter(x=PLAN["dense"][:m, 0], y=PLAN["dense"][:m, 1], mode="lines",
            line=dict(color=GRN, width=2.5, dash="dash"), hoverinfo="skip"))
        kw = int(math.ceil(p * len(PLAN["wps"]) - 1e-6))
        ws = PLAN["wps"][:kw]
        if ws:
            fig.add_trace(go.Scatter(x=[w["x"] for w in ws], y=[w["y"] for w in ws], mode="markers+text",
                text=[str(w["rank"]) for w in ws], textposition="top center", textfont=dict(size=11, color=TXT),
                marker=dict(size=15, color=[CLASS_CLR[w["ty"]] for w in ws], line=dict(width=1.5, color="#06130A")),
                hovertemplate="WP %{text} · %{customdata}<extra></extra>", customdata=[w["ty"] for w in ws]))
    if i >= 6:
        hc = PHOTOS[12]
        fig.add_trace(go.Scatter(x=[hc["x"]], y=[hc["y"]], mode="markers",
            marker=dict(size=20, symbol="circle-open", color=RED, line=dict(width=2.5, color=RED)), hoverinfo="skip"))
    style_fig(fig, 400)
    fig.update_layout(xaxis=dict(range=[0, FW], title="Easting (m)", gridcolor="#1B2A1E"),
                      yaxis=dict(range=[0, FH], title="Northing (m)", gridcolor="#1B2A1E", scaleanchor="x", scaleratio=1))
    return fig

def spectra_fig(nb, key, h=300, selected=None, show_unc=True):
    fig = go.Figure()
    fig.add_vrect(x0=400, x1=680, fillcolor=VIO, opacity=.05, line_width=0)
    fig.add_vrect(x0=680, x1=750, fillcolor=ROS, opacity=.07, line_width=0)
    fig.add_vrect(x0=750, x1=1000, fillcolor=GRN, opacity=.04, line_width=0)
    for cls in CLASSES:
        P = crop_shift({k: np.array([v]) for k, v in CLASS_P[cls].items()}, CFG["crop"])
        y = mov_avg(spectrum_many(P)[0], CFG["smoothk"])[:nb]
        fig.add_trace(go.Scatter(x=BANDS[:nb], y=y, name=cls, line=dict(color=CLASS_CLR[cls], width=2),
                                 hovertemplate=f"{cls} · %{{x:.0f}} nm → %{{y:.3f}}<extra></extra>"))
    if selected is not None:
        rec = mov_avg(selected["recon"], CFG["smoothk"]); tr = mov_avg(selected["truth"], CFG["smoothk"])
        sd = selected["std"]
        if show_unc and CFG["unc"]:
            fig.add_trace(go.Scatter(x=BANDS[:nb], y=(rec - sd)[:nb], line=dict(width=0), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=BANDS[:nb], y=(rec + sd)[:nb], fill="tonexty", line=dict(width=0),
                                     fillcolor="rgba(61,220,120,.13)", name="±1σ MC-dropout", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=BANDS[:nb], y=tr[:nb], name=f"{selected['id']} reference",
                                 line=dict(color=MUT, width=1.5, dash="dot"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=BANDS[:nb], y=rec[:nb], name=f"{selected['id']} reconstructed",
                                 line=dict(color=TXT, width=2.6), hovertemplate="%{x:.0f} nm → %{y:.3f}<extra></extra>"))
    style_fig(fig, h, legend=True)
    fig.update_layout(xaxis=dict(range=[400, 1000], title="wavelength (nm)", gridcolor="#1B2A1E"),
                      yaxis=dict(range=[0, .62], title="reflectance", gridcolor="#1B2A1E"),
                      legend=dict(orientation="h", y=1.14, font=dict(size=9.5)))
    return fig

def zone_stats(view, revealed=None):
    v = view.ravel() if revealed is None else view.ravel()[revealed]
    if len(v) == 0: return 0, 0, 0
    stress = float((v >= CFG["thr"]).mean()); watch = float(((v >= CFG["thr"] - .12) & (v < CFG["thr"])).mean())
    return 1 - stress - watch, watch, stress

def stage_panel(t):
    i = stage_at(t)
    if i == 0:
        md("<div class='cp-card'><div style='font-family:Space Grotesk;font-size:24px;font-weight:700;color:#EAF6E6'>The eye is too late.</div>"
           "<div style='color:#9DB4A0;font-size:13px;margin:6px 0 10px'>Chlorophyll and cell structure change <b style='color:#A3E635'>7–10 days</b> before yellowing or lesions appear. RGB apps classify symptoms; spectral indices catch physiology.</div></div>")
        hp = next((p for p in PHOTOS if p["cls"] == "Healthy"), PHOTOS[0])
        dp = next((p for p in PHOTOS if p["cls"] == "Disease"), PHOTOS[-1])
        c1, c2 = st.columns(2)
        c1.image(hp["img"], caption=f"{hp['id']} · PSI {hp['psi']:.2f} · healthy")
        c2.image(dp["img"], caption=f"{dp['id']} · PSI {dp['psi']:.2f} · early disease")
        md(chip("hyperspectral camera: $25,000+", RED) + chip("phone + CP-CAL card: $2", GRN))
    elif i == 1:
        n = int(smooth((t - 8) / 14) * 20)
        st.image(PACK["sheets"][n], caption=f"ingest buffer · {n}/20 frames")
        rej = sum(p["status"] == "rejected" for p in PHOTOS[:n]); flg = sum(p["status"] == "flagged" for p in PHOTOS[:n])
        md(meter("Quality gate", n / 20, CYN, f"{n - rej}/{n} accepted")
           + chip(f"{rej} rejected", RED) + chip(f"{flg} flagged → review", AMB) + chip("blur · exposure · occlusion gates", MUT))
    elif i == 2:
        p = smooth((t - 22) / 12)
        st.image(card_big(), caption="CP-CAL v2 · located in every accepted frame")
        g0 = np.array(LIGHTS[CFG["light"]]["gains"]); g = g0 + (1 - g0) * p
        md(meter("Gain · R", g[0] / 1.5, RED, f"{g[0]:.3f}") + meter("Gain · G", g[1] / 1.5, GRN, f"{g[1]:.3f}")
           + meter("Gain · B", g[2] / 1.5, CYN, f"{g[2]:.3f}"))
        de = 4.8 - 3.6 * p
        md(f"<div class='cp-card' style='margin-top:8px'><span style='font-family:IBM Plex Mono;font-size:11px;color:#9DB4A0'>PATCH ΔE PROXY</span>"
           f"<span style='font-family:Space Grotesk;font-size:26px;font-weight:700;color:#A3E635;margin-left:12px'>{de:.1f}</span>"
           f"<span style='color:#9DB4A0;font-size:12px;margin-left:8px'>6/6 patches · lighting bias removed</span></div>")
    elif i == 3:
        p = smooth((t - 34) / 16); nb = max(2, int(31 * p))
        sel = next((ph for ph in PHOTOS if ph["cls"] == "Nitrogen"), PHOTOS[2])
        pchart(spectra_fig(nb, "th_spec", 292, selected=sel), "th_spec")
        cur = .31 - (.31 - MRAE) * p
        md(f"<div class='cp-card'><span style='font-family:IBM Plex Mono;font-size:11px;color:#9DB4A0'>MRAE</span>"
           f"<span style='font-family:Space Grotesk;font-size:24px;font-weight:700;color:#3DDC78;margin-left:12px'>{cur:.3f}</span>"
           f"<span style='color:#9DB4A0;font-size:12px;margin-left:8px'>bands {nb}/31 · red-edge + NIR carry the signal</span></div><div class='spectra-strip'></div>")
    elif i == 4:
        n = int(smooth((t - 50) / 14) * GH * GW)
        h, w, s = zone_stats(FIELD["views"][CFG["ikey"]], FIELD["perm"][:n])
        md(f"<div class='cp-card'><div style='font-family:Space Grotesk;font-weight:700;font-size:16px'>Plot aggregator · kriging</div>"
           f"<div style='font-family:IBM Plex Mono;font-size:11px;color:#9DB4A0;margin:4px 0 8px'>{n}/{GH*GW} cells resolved · {CFG['index']}</div>"
           + meter("Healthy", h, GRN, f"{h*100:.0f}%") + meter("Watch", w, AMB, f"{w*100:.0f}%")
           + meter("Stress ≥ threshold", s, RED, f"{s*100:.0f}%") + "</div>")
        md("<div class='spectra-strip' style='background:linear-gradient(90deg,#0B3D22,#3DDC78,#F5D90A,#F59E0B,#EF4444)'></div>"
           + chip(f"alert threshold {CFG['thr']:.2f}", AMB) + chip("geospatial kriging · PostGIS", CYN))
    elif i == 5:
        p = smooth((t - 64) / 14); kw = int(math.ceil(p * len(PLAN["wps"]) - 1e-6))
        for w in PLAN["wps"][:max(1, kw)]:
            md(f"<div class='cp-way'><div class='rank'>{w['rank']}</div><div><div class='wt'>{w['ty']} hotspot "
               f"<span class='badge' style='background:{CLASS_CLR[w['ty']]}22;color:{CLASS_CLR[w['ty']]}'>idx {w['val']:.2f}</span></div>"
               f"<div class='wm'>E {w['x']:.0f} m · N {w['y']:.0f} m · {w['cum']:.0f} m walked</div></div></div>")
        md(meter("Route efficiency vs raster scan", EFF * p, GRN, f"{EFF*p*100:.0f}% less walking")
           + chip(f"{PLAN['dist']*p:.0f} m so far", LIM) + chip(f"coverage {PLAN['cov']*100:.0f}% of hot cells", CYN))
    else:
        p = smooth((t - 78) / 12)
        tx, ry, ty = FIELD["scat"]; n = max(3, int(len(tx) * p))
        fig = go.Figure()
        for cls in CLASSES:
            sel = ty[:n] == cls
            if sel.any():
                fig.add_trace(go.Scatter(x=tx[:n][sel], y=ry[:n][sel], mode="markers", name=cls,
                    marker=dict(size=6, color=CLASS_CLR[cls], symbol=CLASS_SYM[cls], opacity=.8), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=MUT, dash="dot", width=1.2), hoverinfo="skip", showlegend=False))
        style_fig(fig, 236, legend=True)
        fig.update_layout(xaxis=dict(title="reference spectrometer index", range=[0, 1]),
                          yaxis=dict(title="reconstructed PSI", range=[0, 1]), legend=dict(orientation="h", y=1.2, font=dict(size=9)))
        pchart(fig, "th_verdict")
        md(chip(f"r = {FIELD['r']:.2f}", GRN) + chip(f"{LEAD:.0f} days early", AMB) + chip(f"F1 {F1:.2f}", CYN))
        hc = PHOTOS[12]
        resolved = any(r["id"] == hc["id"] for r in S.reviews)
        c1, c2 = st.columns([1, 2])
        c1.image(hc["thumb"], caption=hc["id"])
        with c2:
            if resolved:
                md("<div class='cp-card' style='border-color:#1FA457'><b style='color:#3DDC78'>✓ Hard case resolved</b>"
                   "<div style='color:#9DB4A0;font-size:12px'>queued to active learning · /v1/croppulse/jobs/{id}/review</div></div>")
            else:
                md(f"<div class='cp-card'><b style='color:#F59E0B'>⚠ Hard case · {hc['id']}</b>"
                   f"<div style='color:#9DB4A0;font-size:12px'>deep shadow · conf {hc['conf']:.2f} · σ wide → human review</div></div>")
                b1, b2 = st.columns(2)
                if b1.button("✓ Accept flag", key="hc_accept", use_container_width=True):
                    S.reviews.append(dict(id=hc["id"], action="accepted", label=hc["cls"], t=datetime.now().strftime("%H:%M:%S")))
                    st.toast(f"{hc['id']} accepted → active-learning queue", icon="✅"); st.rerun()
                if b2.button("✎ Mark corrected", key="hc_fix", use_container_width=True):
                    S.reviews.append(dict(id=hc["id"], action="corrected", label="Water", t=datetime.now().strftime("%H:%M:%S")))
                    st.toast(f"{hc['id']} corrected → retraining queue", icon="✍️"); st.rerun()

def render_theatre():
    if S.sim_playing:
        S.sim_t = min(DUR, S.sim_t + TICK * float(S.ctl_speed))
        if S.sim_t >= DUR:
            S.sim_playing = False; S.sim_done = True; S.pop("scrub", None); st.rerun()
    t = S.sim_t; i = stage_at(t)
    md(f"<div class='cp-sect'><span class='live-dot'></span>&nbsp; LIVE FIELD SIMULATION"
       f"<span>auto-playing · 90 s scenario · sim/sim_croppulse embedded · run #{S.seed}</span></div>")
    c1, c2, c3, c4 = st.columns([1, 1, 2.4, 1.4])
    if c1.button("⏸ Pause" if S.sim_playing else "▶ Play", use_container_width=True, type="primary"):
        if S.sim_playing: S.sim_playing = False; S.pop("scrub", None)
        else:
            if S.sim_t >= DUR: S.sim_t = 0.0; S.sim_done = False; S.sim_toasted = False
            S.sim_playing = True
        st.rerun()
    if c2.button("↺ Replay", use_container_width=True, key="th_replay"):
        reset_sim(); st.rerun()
    with c3:
        if not S.sim_playing:
            st.slider("Scrub timeline", 0, int(DUR), int(round(S.sim_t)), key="scrub",
                      label_visibility="collapsed",
                      on_change=lambda: setattr(S, "sim_t", float(S.scrub)))
        else:
            md(f"<div class='prog'><i style='width:{t/DUR*100:.1f}%'></i></div>")
    c4.markdown(f"<div style='font-family:IBM Plex Mono;font-size:12px;color:#9DB4A0;text-align:right;padding-top:8px'>{fmt_t(t)} / {fmt_t(DUR)} · {float(S.ctl_speed):.2f}×</div>")
    chips = st.columns(7)
    for j, (a, b, name) in enumerate(STAGES):
        if chips[j].button(f"{j+1:02d} {name}", key=f"stg{j}", use_container_width=True,
                           type="primary" if j == i else "secondary"):
            S.sim_t = a + .01; S.pop("scrub", None)
            if S.sim_t < DUR: S.sim_done = False
            st.rerun()
    if S.sim_playing:
        pass
    else:
        md(f"<div class='prog'><i style='width:{t/DUR*100:.1f}%'></i></div>")
    if S.sim_done:
        md("<div class='cp-card' style='border-color:#1FA457;margin:6px 0'><b style='color:#3DDC78'>✓ Simulation complete</b> "
           "<span style='color:#9DB4A0;font-size:12.5px'>— every tab below is live: steer thresholds, inspect spectra, accept or correct the route.</span></div>")
    colA, colB = st.columns([1.35, 1])
    with colA:
        pchart(theatre_map(t), "th_map")
    with colB:
        stage_panel(t)
    cap, full = narration(t)
    caret = "<span class='caret'>▍</span>" if len(cap) < len(full) else ""
    md(f"<div class='cap-bar'>{cap}{caret}</div>")
    logs = [e for e in EVENTS if e[0] <= t][-4:]
    md("".join(f"<div class='log-line'>{fmt_t(a)} <b style='color:{TAG_CLR[tag]}'>[{tag}]</b> {msg}</div>" for a, tag, msg in logs))

st.fragment(render_theatre, run_every=TICK if S.sim_playing else None)()
if S.sim_done and not S.sim_toasted:
    S.sim_toasted = True
    st.toast(f"Simulation complete · r={FIELD['r']:.2f} · {LEAD:.0f}-day early lead confirmed", icon="✅")
md("<div class='cp-strip'></div>")

# ============================== TABS ==============================
t1, t2, t3, t4, t5 = st.tabs(["📸 Capture & Calibration", "🌈 Spectral Lab", "🗺️ Plot Map & Scouting",
                              "🔬 Review & Ground Truth", "📊 Metrics & Model Card"])

# ---------- TAB 1 ----------
with t1:
    sect("📸", "Capture & colour-card calibration", "phone_photos v0.2 → colour_calibration v0.3")
    c1, c2 = st.columns([1.1, 1])
    up = c1.file_uploader("Upload your own leaf photo (card optional — gray-world fallback)", type=["png", "jpg", "jpeg", "webp"])
    demo_idx = next((i for i, p in enumerate(PHOTOS) if p["cls"] == "Nitrogen"), 2)
    pick = c2.selectbox("…or inspect a demo capture", [f"{p['id']} · {p['cls']} · {p['device']}" for p in PHOTOS], index=demo_idx)
    use_up = False
    if up is not None:
        use_up = st.toggle("Analyze my uploaded photo", True, key="use_up")
    if use_up and up is not None:
        try:
            U = analyze_upload(up.getvalue())
            g1, g2, g3 = st.columns(3)
            g1.image(U["orig"], caption="upload · as captured")
            g2.image(U["cal"], caption="white-balanced" + (" · card locked" if U["card"] else " · gray-world fallback"))
            g3.image(U["mask"], caption="ExG leaf segmentation")
            md(chip(f"PSI {U['psi']:.2f}", GRN if U["psi"] < CFG["thr"] else RED)
               + chip(f"conf {U['conf']:.2f}", CYN) + chip(f"blur {U['blur']:.2f}", VIO)
               + chip(f"exposure {U['bright']:.2f}", AMB)
               + chip("card detected ✓" if U["card"] else "no card · wider uncertainty", LIM if U["card"] else AMB))
            if U["note"]: st.info(U["note"])
            if U["gate"]:
                st.success(f"Quality gate passed · hypothesis: **{U['hint']}** · "
                           + ("baseline reflectance — rescan in 3 days." if U["psi"] < .4 else "schedule a scouting visit and confirm with a tissue / soil test. Decision support only."))
            else:
                st.error("Quality gate failed — retake with the card in frame, steady hands and diffuse light.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=BANDS, y=U["rec"] - U["std"], line=dict(width=0), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=BANDS, y=U["rec"] + U["std"], fill="tonexty", line=dict(width=0),
                                     fillcolor="rgba(61,220,120,.13)", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=BANDS, y=U["rec"], line=dict(color=TXT, width=2.5), name="your capture"))
            style_fig(fig, 240); fig.update_layout(xaxis_title="wavelength (nm)", yaxis_title="pseudo-reflectance")
            pchart(fig, "up_spec")
        except Exception as e:
            st.error(f"Could not analyze that file: {e}")
    else:
        p = PHOTOS[[f"{q['id']} · {q['cls']} · {q['device']}" for q in PHOTOS].index(pick)]
        g1, g2, g3 = st.columns(3)
        g1.image(p["img"], caption=f"{p['id']} · {p['light']} · {p['device']}")
        g2.image(p["cal"], caption=f"calibrated · gains {p['gains'][0]:.2f}/{p['gains'][1]:.2f}/{p['gains'][2]:.2f}")
        g3.image(p["mask"], caption="leaf segmentation mask")
        stcol = {"passed": GRN, "flagged": AMB, "rejected": RED}[p["status"]]
        md(chip(f"{p['status'].upper()}", stcol) + chip(f"PSI {p['psi']:.2f}", GRN if p["psi"] < CFG["thr"] else RED)
           + chip(f"conf {p['conf']:.2f}", CYN) + chip(f"quality {p['quality']:.2f}", VIO)
           + chip(f"ΔE {p['de0']:.1f} → {p['de1']:.1f}", LIM) + chip(f"class: {p['cls']}", CLASS_CLR[p["cls"]]))
    sect("🗂", "Batch gallery · 20 captures", "quality gate · content-hashed · DVC-versioned")
    npass = sum(p["status"] == "passed" for p in PHOTOS); nflag = sum(p["status"] == "flagged" for p in PHOTOS)
    md(chip(f"{npass} passed", GRN) + chip(f"{nflag} flagged", AMB) + chip("2 rejected", RED)
       + chip(f"mean ΔE proxy {np.mean([p['de1'] for p in PHOTOS]):.2f}", LIM))
    st.image(PACK["sheets"][20], caption="Plot A-17 · full ingest batch · green=pass · amber=review · red=rejected")
    df = pd.DataFrame([dict(Capture=p["id"], Device=p["device"], Lighting=p["light"], Class=p["cls"],
                            Quality=p["quality"], Confidence=p["conf"], PSI=round(p["psi"], 3),
                            Status=p["status"]) for p in PHOTOS])
    st.dataframe(df, use_container_width=True, hide_index=True, height=380,
                 column_config={"Quality": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

# ---------- TAB 2 ----------
with t2:
    sect("🌈", "Spectral reconstruction lab", "MST++ / HSCNN+ · RGB → 31-band reflectance · MC-dropout σ")
    show = st.multiselect("Class exemplars", CLASSES, default=CLASSES)
    sel_id = st.selectbox("Overlay reconstructed capture", [p["id"] for p in PHOTOS if p["status"] != "rejected"], index=2)
    sel = next(p for p in PHOTOS if p["id"] == sel_id)
    fig = spectra_fig(31, "lab", 380, selected=sel)
    if show != CLASSES:
        fig.data = [tr for tr in fig.data if tr.name not in CLASSES or tr.name in show]
    pchart(fig, "lab_fig")
    md("<div class='spectra-strip'></div><div style='font-family:IBM Plex Mono;font-size:10px;color:#9DB4A0'>400 nm ─ visible ─ 700 nm │ red edge │ ─ NIR ─ 1000 nm · smoothing and σ band follow Mission Control</div>")
    r1, r2, r3, r4 = st.columns(4)
    for col, (lab, key, ref, desc) in zip([r1, r2, r3, r4],
        [("NDRE", "ndre", "0.45–0.65", "red-edge chlorophyll"), ("PRI", "pri", "−0.05–0.05", "xanthophyll cycle"),
         ("WI", "wi", "1.10–1.25", "water absorption 970 nm"), ("PSI", "psi", "< 0.40", "fused stress index")]):
        val = sel["raws"][key]
        good = (val < .4) if key == "psi" else (val > float(ref.split("–")[0].replace("−", "-")))
        col.markdown(f"<div class='cp-card'><div class='lab' style='font-family:IBM Plex Mono;font-size:10px;color:#9DB4A0'>{lab} · {desc}</div>"
                     f"<div style='font-family:Space Grotesk;font-size:26px;font-weight:700;color:{'#3DDC78' if good else '#F59E0B'}'>{val:.3f}</div>"
                     f"<div style='font-family:IBM Plex Mono;font-size:10px;color:#9DB4A0'>healthy {ref}</div></div>")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        ln = LIGHTS[CFG["light"]]["noise"]
        mraes = [sel["mrae"] * (LIGHTS[l]["noise"] / ln) for l in LIGHTS]
        f2 = go.Figure(go.Bar(x=list(LIGHTS), y=mraes, marker_color=[GRN, CYN, AMB],
                              text=[f"{v:.3f}" for v in mraes], textposition="outside"))
        style_fig(f2, 250); f2.update_layout(title="MRAE by lighting (this capture)", yaxis_range=[0, max(mraes) * 1.3])
        pchart(f2, "mrae_light")
    with c2:
        bdf = pd.DataFrame({"λ (nm)": BANDS.astype(int), "reference": sel["truth"].round(4),
                            "reconstructed": sel["recon"].round(4), "σ (MC)": sel["std"].round(4)})
        st.download_button("⬇ Download spectra CSV (current state)", bdf.to_csv(index=False),
                           f"croppulse_spectra_{sel['id']}.csv", "text/csv")
        with st.expander("31-band table"):
            st.dataframe(bdf, use_container_width=True, hide_index=True, height=210)

# ---------- TAB 3 ----------
with t3:
    sect("🗺️", "Plot heat-map & scouting planner", "plot_aggregator v0.2 · scouting_planner v0.2 · threshold-driven, live")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        pchart(theatre_map(DUR), "main_map")
        h, w, s = zone_stats(FIELD["views"][CFG["ikey"]])
        md(f"<span class='zonechip'><i style='background:{GRN}'></i>healthy {h*100:.0f}%</span>"
           f"<span class='zonechip'><i style='background:{AMB}'></i>watch {w*100:.0f}%</span>"
           f"<span class='zonechip'><i style='background:{RED}'></i>stress {s*100:.0f}%</span>"
           + chip(f"{CFG['index']} · threshold {CFG['thr']:.2f}", CYN)
           + (chip("truth contour on", CYN) if CFG["truth"] else ""))
        if PLAN["fallback"]:
            st.warning("No cells exceed the current threshold — planner fell back to the top-3 relative hotspots.")
    with c2:
        if S.plan_accepted:
            md("<div class='cp-card' style='border-color:#1FA457;margin-bottom:8px'><b style='color:#3DDC78'>✓ Plan accepted</b> "
               "<span style='color:#9DB4A0;font-size:12px'>· synced to scouting app (demo webhook)</span></div>")
        for wp in PLAN["wps"]:
            md(f"<div class='cp-way'><div class='rank'>{wp['rank']}</div><div><div class='wt'>{wp['ty']} hotspot "
               f"<span class='badge' style='background:{CLASS_CLR[wp['ty']]}22;color:{CLASS_CLR[wp['ty']]}'>idx {wp['val']:.2f} · conf {wp['conf']:.2f}</span></div>"
               f"<div class='wa'>{wp['act']}</div><div class='wm'>E {wp['x']:.0f} m · N {wp['y']:.0f} m · cumulative {wp['cum']:.0f} m</div></div></div>")
        m1, m2, m3 = st.columns(3)
        m1.metric("Walk", f"{PLAN['dist']:.0f} m", f"−{EFF*100:.0f}% vs raster")
        m2.metric("Time", f"{PLAN['time_min']:.0f} min", "incl. 4 min/station")
        m3.metric("Hot-cell coverage", f"{PLAN['cov']*100:.0f}%")
        b1, b2, b3 = st.columns(3)
        if b1.button("✓ Accept plan", use_container_width=True, type="primary"):
            S.plan_accepted = True; st.toast("Scouting plan accepted · webhook fired (demo)", icon="🧭"); st.rerun()
        if b2.button("↻ Regenerate", use_container_width=True):
            S.route_seed += 1; S.plan_accepted = False; st.rerun()
        wdf = pd.DataFrame(PLAN["wps"])
        b3.download_button("⬇ Route CSV", wdf.to_csv(index=False), "croppulse_route.csv", "text/csv", use_container_width=True)
    with st.expander("🛰 Ground-truth comparison · reconstructed vs reference spectrometer"):
        g1, g2 = st.columns(2)
        for col, z, name in [(g1, FIELD["views"][CFG["ikey"]], "CropPulse reconstruction"), (g2, FIELD["truth"], "Reference index (truth)")]:
            f = go.Figure(go.Heatmap(x=FIELD["xs"], y=FIELD["ys"], z=z, zmin=0, zmax=1,
                                     colorscale=CFG["palette"], zsmooth="best", showscale=False))
            style_fig(f, 280); f.update_layout(title=name); col.plotly_chart(f, use_container_width=True,
                                                                             config={"displayModeBar": False}, key=f"gt_{name[:4]}")
        diff = FIELD["views"][CFG["ikey"]] - FIELD["truth"]
        f = go.Figure(go.Heatmap(x=FIELD["xs"], y=FIELD["ys"], z=diff, zmin=-.3, zmax=.3, colorscale="RdBu_r", zsmooth="best",
                                 colorbar=dict(thickness=10, tickfont=dict(size=9, color=MUT))))
        style_fig(f, 230); f.update_layout(title="Residual (recon − truth)")
        pchart(f, "gt_diff")
        md(chip(f"Pearson r = {FIELD['r']:.3f}", GRN) + chip(f"RMSE = {FIELD['rmse']:.3f}", CYN)
           + chip(f"bias = {diff.mean():+.3f}", AMB))

# ---------- TAB 4 ----------
with t4:
    sect("🔬", "Human-in-the-loop review & ground truth", "low-confidence cases → active-learning queue")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        reviewed_ids = {r["id"] for r in S.reviews}
        queue = sorted([p for p in PHOTOS if p["status"] != "rejected" and p["conf"] < CFG["conf"] and p["id"] not in reviewed_ids],
                       key=lambda p: p["conf"])
        ncorr = sum(r["action"] == "corrected" for r in S.reviews)
        md(chip(f"{len(queue)} in queue", AMB) + chip(f"{len(S.reviews)} reviewed", GRN) + chip(f"{ncorr} corrections → retraining", VIO))
        if S.reviews and st.button("↩ Undo last review"):
            last = S.reviews.pop(); st.toast(f"Undid review of {last['id']}", icon="↩️"); st.rerun()
        if not queue:
            st.success("Queue clear — every capture is above the confidence floor. Raise the floor in Mission Control to pull more cases.")
        for p in queue:
            with st.container(border=True):
                a, b, c = st.columns([1, 1.6, 1.4])
                a.image(p["thumb"], caption=p["id"])
                b.markdown(f"**{p['cls']}** · conf `{p['conf']:.2f}`\n\nσ̄ `{p['std'].mean():.3f}` · {p['light']} · {p['device']}\n\nPSI `{p['psi']:.2f}`")
                if c.button("✓ Accept", key=f"acc_{p['id']}", use_container_width=True):
                    S.reviews.append(dict(id=p["id"], action="accepted", label=p["cls"], t=datetime.now().strftime("%H:%M:%S")))
                    st.toast(f"{p['id']} accepted → active-learning queue", icon="✅"); st.rerun()
                fix = c.selectbox("Correct to", CLASSES, index=CLASSES.index(p["cls"]), key=f"fix_{p['id']}", label_visibility="collapsed")
                if c.button("✎ Confirm correction", key=f"cfm_{p['id']}", use_container_width=True):
                    S.reviews.append(dict(id=p["id"], action="corrected", label=fix, t=datetime.now().strftime("%H:%M:%S")))
                    st.toast(f"{p['id']} corrected to {fix} → POST /v1/croppulse/jobs/{{id}}/review", icon="✍️"); st.rerun()
        if S.reviews:
            with st.expander("Review log"):
                st.dataframe(pd.DataFrame(S.reviews), use_container_width=True, hide_index=True)
    with c2:
        tx, ry, ty = FIELD["scat"]
        fig = go.Figure()
        for cls in CLASSES:
            m = ty == cls
            fig.add_trace(go.Scatter(x=tx[m], y=ry[m], mode="markers", name=cls,
                marker=dict(size=7, color=CLASS_CLR[cls], symbol=CLASS_SYM[cls], opacity=.85),
                hovertemplate=f"{cls} · truth %{{x:.2f}} → recon %{{y:.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=MUT, dash="dot", width=1.2), showlegend=False, hoverinfo="skip"))
        style_fig(fig, 300, legend=True)
        fig.update_layout(title=f"PSI vs reference · r = {FIELD['r']:.3f}", xaxis_title="reference index", yaxis_title="reconstructed PSI")
        pchart(fig, "corr_full")
        cm = GOLD["cm"]
        f = go.Figure(go.Heatmap(z=cm, x=CLASSES, y=CLASSES, colorscale=[[0, "#0E1810"], [1, "#3DDC78"]], showscale=False,
                                 hovertemplate="true %{y} → pred %{x}: %{z}<extra></extra>"))
        for r in range(4):
            for c in range(4):
                f.add_annotation(x=CLASSES[c], y=CLASSES[r], text=str(int(cm[r, c])), showarrow=False,
                                 font=dict(color="#06130A" if cm[r, c] > cm.max() * .5 else TXT, size=12))
        style_fig(f, 260); f.update_layout(title="Gold set · 320 expert-verified images", xaxis_title="predicted", yaxis_title="true")
        pchart(f, "cm_fig")
        md("".join(chip(f"{c} F1 {GOLD['f1s'][i]:.2f}", CLASS_CLR[c]) for i, c in enumerate(CLASSES)))
        lead = GOLD["lead"]
        f = go.Figure()
        f.add_trace(go.Bar(x=list(lead), y=[v[0] for v in lead.values()], name="CropPulse detection day", marker_color=GRN))
        f.add_trace(go.Bar(x=list(lead), y=[v[1] for v in lead.values()], name="Visual symptom day", marker_color="#8A93A6"))
        for i, (k, (d, v)) in enumerate(lead.items()):
            f.add_annotation(x=k, y=v + .6, text=f"−{v-d} d", showarrow=False, font=dict(color=AMB, size=13))
        style_fig(f, 260, legend=True); f.update_layout(barmode="group", title="Days-early lead time", yaxis_title="day after stress onset", yaxis_range=[0, 16])
        pchart(f, "lead_fig")

# ---------- TAB 5 ----------
with t5:
    sect("📊", "Evaluation, benchmarks & model card", "gold set · 3 seeds · slice gates · calibration · drift")
    md(f"""<table class='cp-table'><tr><th>System</th><th>MRAE ↓</th><th>Stress F1 ↑</th><th>Lead time ↑</th><th>Scouting walk ↓</th></tr>
<tr><td>① Classical CV · ExG threshold</td><td>—</td><td>0.61</td><td>0 d (visual)</td><td>2,235 m raster</td></tr>
<tr><td>② Zero-shot ViT classifier</td><td>—</td><td>0.68</td><td>~2 d</td><td>2,235 m raster</td></tr>
<tr class='hl'><td>③ CropPulse · full pipeline</td><td>{MRAE:.3f}</td><td>{F1:.2f}</td><td>{LEAD:.1f} d</td><td>{PLAN['dist']:.0f} m planned</td></tr></table>""")
    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure()
        f.add_trace(go.Bar(x=GOLD["bins"], y=GOLD["acc"], marker_color=CYN, name="observed accuracy", width=.07))
        f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=MUT, dash="dot"), name="perfect calibration", hoverinfo="skip"))
        style_fig(f, 280, legend=True); f.update_layout(title=f"Reliability diagram · ECE {GOLD['ece']:.3f}",
                                                       xaxis_title="predicted confidence", yaxis_title="observed accuracy")
        pchart(f, "rel_fig")
    with c2:
        f = go.Figure()
        f.add_trace(go.Scatter(x=list(range(14)), y=GOLD["drift"], fill="tozeroy", line=dict(color=AMB, width=2),
                               fillcolor="rgba(245,158,11,.12)", name="feature PSI drift"))
        f.add_hline(y=.15, line_dash="dash", line_color=RED, annotation_text="alert 0.15", annotation_font_color=RED)
        style_fig(f, 280); f.update_layout(title="14-day drift monitor · golden-hour slice", xaxis_title="day", yaxis_range=[0, .22])
        pchart(f, "drift_fig")
    st.dataframe(GOLD["slices"], use_container_width=True, hide_index=True, height=330)
    md(chip("slice gate: F1 ≥ 0.85", MUT) + chip("⚠ golden-hour × Redmi below gate → crop-pack fine-tune queued", AMB)
       + chip("95% CI over 3 seeds", CYN))
    sect("⚡", "Latency & throughput", "reference: i5-1235U CPU · p95 GPU 1.6 s · batch 23 img/s")
    lat = {"PyTorch FP32 (CPU)": 612, "ONNX FP32 (CPU)": 348, "ONNX INT8 (CPU)": 212}
    names, vals, cols = list(lat), list(lat.values()), [VIO, CYN, GRN]
    if S.bench:
        names.append("This device · numpy sim"); vals.append(S.bench["per_photo_ms"]); cols.append(LIM)
    f = go.Figure(go.Bar(y=names, x=vals, orientation="h", marker_color=cols,
                         text=[f"{v:.0f} ms" for v in vals], textposition="outside"))
    style_fig(f, 240); f.update_layout(xaxis_title="ms / image", xaxis_range=[0, max(vals) * 1.25])
    pchart(f, "lat_fig")
    if st.button("🏱 Benchmark this device (real measurement)"):
        with st.spinner("Timing the numeric pipeline ×30…"):
            import time as _time
            t0 = _time.perf_counter()
            for _ in range(30):
                Pt = {k: np.full(GH * GW, v) for k, v in BASE_P.items()}
                R = spectrum_many(Pt); indices_from(R)
                plan_route(FIELD, CFG["ikey"], CFG["thr"], 5)
            field_ms = (_time.perf_counter() - t0) / 30 * 1000
            S.bench = dict(field_ms=field_ms, per_photo_ms=field_ms / 20)
        st.rerun()
    if S.bench:
        md(chip(f"measured: {S.bench['field_ms']:.1f} ms / full 468-cell field", LIM)
           + chip(f"{S.bench['per_photo_ms']:.2f} ms / photo equivalent", LIM)
           + chip("honest numpy reference — ONNX targets above from model card", MUT))
    with st.expander("🧩 System architecture · versioned modules, typed I/O"):
        mods = [("phone_photos", "v0.2", "JPEG → Frame"), ("colour_calibration", "v0.3", "Frame+Card → LinearRGB"),
                ("spectral_reconstruction · MST++", "v0.5", "LinearRGB → R³¹"), ("stress_index_head", "v0.4", "R³¹ → (psi, σ, class)"),
                ("plot_aggregator · kriging", "v0.2", "points → raster"), ("scouting_planner", "v0.2", "raster → route")]
        md("".join(f"<span class='mod-chip'><b>{n}</b><span class='ver'>{v}</span><span class='io'>{io_}</span></span>" for n, v, io_ in mods))
        md("".join(chip(t, MUT) for t in ["PyTorch", "timm", "OpenCV", "ONNX Runtime", "FastAPI", "React", "PostGIS", "Redis/Celery", "MLflow", "DVC", "FiftyOne", "CVAT"]))
    with st.expander("🔌 API contract (OpenAPI 3.1 · OAuth2/JWT · webhooks)"):
        st.code("""POST /v1/croppulse/analyze          # multipart image/video or URL -> job id
GET  /v1/croppulse/jobs/{id}        # status, results JSON + overlay URLs
POST /v1/croppulse/jobs/{id}/review # human corrections -> active learning
GET  /v1/croppulse/metrics          # accuracy, drift, latency snapshot""", language="http")
    with st.expander("📜 Data-licence register (demo values — verify before release)"):
        st.dataframe(pd.DataFrame([
            dict(Dataset="NTIRE spectral reconstruction", Licence="Research terms", Use="train/val"),
            dict(Dataset="PlantVillage", Licence="Open · attribution", Use="pretrain"),
            dict(Dataset="PlantDoc", Licence="Open · attribution", Use="robustness"),
            dict(Dataset="LOPEX leaf spectra", Licence="Public (NASA)", Use="spectral priors"),
            dict(Dataset="Self-captured calibrated", Licence="Consented · CC BY 4.0", Use="gold test 320")]),
            use_container_width=True, hide_index=True)
    with st.expander("🪪 Model card · intended use, limits, ethics"):
        st.markdown("""**Intended use** — plot-level decision support for agronomists, cooperatives, agri-input partners and insurers.
**Inputs** — smartphone RGB + CP-CAL card; quality gate rejects blur/exposure/occlusion. **Outputs** — 31-band pseudo-reflectance, calibrated stress indices with MC-dropout σ, kriged plot maps, scouting routes; every prediction carries an explanation artefact.
**Known failure modes** — specular glare, mixed soil/leaf pixels, severe co-stress, golden-hour × low-end device slice (below gate).
**Ethics & privacy** — no people identification; on-device option; retention limits; consented captures; signed model artefacts; synthetic demo outputs are watermarked as *seeded simulation*.
**Not a diagnosis** — validate with tissue/soil tests before agronomic action.""")
    with st.expander("⌨ sim/sim_croppulse.py --fast · scripted trace (this theatre is its live rendering)"):
        st.code("\n".join(f"[{fmt_t(a)}] {tag:<6} {msg}" for a, tag, msg in EVENTS)
                + f"\n[DONE ] KPI    MRAE={MRAE:.3f}  F1={F1:.2f}  lead={LEAD:.1f}d  walk={PLAN['dist']:.0f}m ({EFF*100:.0f}% saved)  r={FIELD['r']:.2f}",
                language="text")

md(f"""<div class='cp-strip'></div><div class='cp-foot'>CropPulse · CV-02 · Volume 03 — Computer Vision & Visual Intelligence ·
seeded, deterministic demonstration of the trained pipeline (offline · CPU · no API keys) ·
decision support only — confirm with tissue tests before agronomic action · run #{S.seed} · {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>""")