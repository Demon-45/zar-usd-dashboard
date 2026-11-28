"""
ZAR/USD International Parity Dashboard
IFM CIA 1A - AI Assisted Financial Modelling
Currency pair: South African Rand per US Dollar (FRED: EXSFUS)
Home country = South Africa (ZA), Foreign country = United States (US)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ------------------------------------------------------------------ setup
ORANGE = "#e84908"
TEAL = "#4ea8ff"  # sky blue
VIOLET = "#a78bfa"
MINT = "#34d399"
PINK = "#f472b6"
GREY = "#8a93a6"
GREEN = "#2fbf71"
RED = "#e5484d"
BG = "#0b0d12"
CARD = "#161a23"

st.set_page_config(page_title="ZAR/USD Parity Dashboard", page_icon="R", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{background:{BG}; color:#e6e8ee;}}
    [data-testid='stSidebar'] {{background:{CARD};}}
    [data-testid='stHeader'] {{background:rgba(0,0,0,0);}}
    .block-container {{padding-top: 1.6rem;}}
    .kpi {{background:{CARD}; border:1px solid #232938; border-radius:12px; padding:14px 16px;}}
    .kpi .lbl {{color:{GREY}; font-size:0.78rem; text-transform:uppercase; letter-spacing:.06em;}}
    .kpi .val {{color:#f2f3f7; font-size:1.55rem; font-weight:700; margin-top:2px;}}
    .kpi .sub {{color:{GREY}; font-size:0.78rem;}}
    .badge {{display:inline-block; padding:10px 18px; border-radius:999px; font-weight:800;
             font-size:1.05rem; letter-spacing:.04em;}}
    .note {{color:{GREY}; font-size:0.85rem;}}
    h1, h2, h3 {{color:#f2f3f7;}}
    </style>
    """,
    unsafe_allow_html=True,
)

HERE = Path(__file__).parent
_candidates = [HERE / "fred_zar_usd_monthly.csv", HERE / "data" / "fred_zar_usd_monthly.csv"]
DATA = next((p for p in _candidates if p.exists()), _candidates[0])


@st.cache_data
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"]).set_index("date").sort_index()
    df.columns = ["S", "CPI_US", "CPI_ZA", "i_ZA", "i_US"]
    return df


def build(df: pd.DataFrame, base: pd.Timestamp) -> pd.DataFrame:
    d = df.copy()
    # Inflation, year on year (%)
    d["pi_ZA"] = d["CPI_ZA"].pct_change(12) * 100
    d["pi_US"] = d["CPI_US"].pct_change(12) * 100
    d["infl_diff"] = d["pi_ZA"] - d["pi_US"]
    # Relative PPP implied spot rate
    S0, Pz0, Pu0 = d.loc[base, ["S", "CPI_ZA", "CPI_US"]]
    d["S_ppp"] = S0 * (d["CPI_ZA"] / Pz0) / (d["CPI_US"] / Pu0)
    d["misalign"] = (d["S"] / d["S_ppp"] - 1) * 100  # + = ZAR undervalued
    # Interest rate parity
    d["i_diff"] = d["i_ZA"] - d["i_US"]
    d["dS_yoy"] = d["S"].pct_change(12) * 100  # + = ZAR depreciated vs USD
    d["dS_fwd12"] = (d["S"].shift(-12) / d["S"] - 1) * 100  # realised next 12m
    d["uip_exp"] = ((1 + d["i_ZA"] / 100) / (1 + d["i_US"] / 100) - 1) * 100
    d["uip_error"] = d["dS_fwd12"] - d["uip_exp"]
    # CIP-implied 3-month forward and annualised forward premium
    d["F_3m"] = d["S"] * (1 + d["i_ZA"] / 400) / (1 + d["i_US"] / 400)
    d["fwd_prem"] = (d["F_3m"] / d["S"] - 1) * 400
    # Uncovered carry: borrow USD, invest in ZAR T-bills, roll monthly
    d["carry_m"] = (d["S"] / d["S"].shift(-1)) * (1 + d["i_ZA"] / 1200) - (1 + d["i_US"] / 1200)
    d["carry_12m"] = (d["S"] / d["S"].shift(-12)) * (1 + d["i_ZA"] / 100) - (1 + d["i_US"] / 100)
    # International Fisher Effect
    d["real_ZA"] = d["i_ZA"] - d["pi_ZA"]
    d["real_US"] = d["i_US"] - d["pi_US"]
    d["real_diff"] = d["real_ZA"] - d["real_US"]
    d["ife_gap"] = d["i_diff"] - d["infl_diff"]
    return d


raw = load_raw()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"<h3 style='color:{ORANGE};margin-bottom:0'>ZAR / USD</h3>", unsafe_allow_html=True)
    st.caption("South African Rand per US Dollar, monthly, FRED")
    months = raw.index[12:]  # first 12 months reserved for YoY base
    start, end = st.select_slider(
        "Analysis window",
        options=list(months),
        value=(pd.Timestamp("2000-01-01"), months[-1]),
        format_func=lambda x: x.strftime("%b %Y"),
    )
    base = st.selectbox(
        "PPP base period (S assumed at equilibrium)",
        options=[pd.Timestamp(f"{y}-01-01") for y in range(2000, 2025)],
        index=0,
        format_func=lambda x: x.strftime("%b %Y"),
    )
    band = st.slider("Fair-value band for badge (+/- %)", 0.0, 15.0, 5.0, 0.5)
    st.markdown("---")
    st.markdown(
        "<span class='note'>Series: EXSFUS, ZAFCPIALLMINMEI, CPIAUCSL, INTGSTZAM193N, TB3MS. "
        "Sample ends Jan 2025, the last month of South African CPI on FRED.</span>",
        unsafe_allow_html=True,
    )

full = build(raw, base)
d = full.loc[start:end]


def layout(fig, h=430, y2=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=h,
        margin=dict(l=10, r=10, t=50, b=10),
        title=dict(y=0.97, x=0.01, font=dict(size=15)),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        font=dict(color="#d7dbe4"),
    )
    fig.update_xaxes(gridcolor="#1f2430", zeroline=False)
    fig.update_yaxes(gridcolor="#1f2430", zerolinecolor="#39404f")
    return fig


def kpi(col, label, value, sub=""):
    col.markdown(
        f"<div class='kpi'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
        f"<div class='sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ header
st.markdown(
    f"<h1 style='margin-bottom:0'>South African Rand vs US Dollar "
    f"<span style='color:{ORANGE}'>Parity Dashboard</span></h1>",
    unsafe_allow_html=True,
)
st.markdown(
    f"<span class='note'>Relative PPP, interest rate parity, carry trade and the International Fisher "
    f"Effect | {start:%b %Y} to {end:%b %Y} | quote: ZAR per 1 USD (a rise means the rand weakens)</span>",
    unsafe_allow_html=True,
)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(
    ["PPP & Currency Misalignment", "Interest Rate Parity & Carry Trade", "International Fisher Effect", "Data"]
)

# ================================================================== TAB 1
with tab1:
    last = d.dropna(subset=["misalign"]).iloc[-1]
    m = last["misalign"]
    if m > band:
        status, colr = "ZAR UNDERVALUED", GREEN
        expl = "The rand trades weaker than relative PPP implies (actual S above PPP S)."
    elif m < -band:
        status, colr = "ZAR OVERVALUED", RED
        expl = "The rand trades stronger than relative PPP implies (actual S below PPP S)."
    else:
        status, colr = ("NEAR FAIR VALUE, LEANING UNDERVALUED" if m >= 0 else "NEAR FAIR VALUE, LEANING OVERVALUED"), ORANGE
        expl = f"Misalignment is inside the +/-{band:.1f}% fair-value band."

    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    c1.markdown(
        f"<div class='kpi'><div class='lbl'>Status as of {last.name:%b %Y}</div>"
        f"<div style='margin-top:8px'><span class='badge' style='background:{colr}22;color:{colr};"
        f"border:1.5px solid {colr}'>{status}</span></div><div class='sub' style='margin-top:8px'>{expl}</div></div>",
        unsafe_allow_html=True,
    )
    kpi(c2, "Actual spot", f"{last['S']:.2f}", "ZAR per USD")
    kpi(c3, "PPP implied spot", f"{last['S_ppp']:.2f}", f"base {base:%b %Y}")
    kpi(c4, "Misalignment", f"{m:+.1f}%", "(S / S_PPP) - 1")
    st.write("")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["S"], name="Actual spot (ZAR/USD)", line=dict(color=ORANGE, width=2.6)))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"], name="Relative PPP implied spot", line=dict(color=TEAL, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"] * (1 + band / 100), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"] * (1 - band / 100), fill="tonexty", fillcolor="rgba(78,168,255,0.10)",
                             line=dict(width=0), name=f"Fair-value band (+/-{band:.0f}%)", hoverinfo="skip"))
    fig.update_layout(title="Actual Spot Rate vs PPP Implied Spot Rate")
    fig.update_yaxes(title="ZAR per USD")
    st.plotly_chart(layout(fig, 470), width="stretch")

    fig2 = go.Figure(go.Bar(x=d.index, y=d["misalign"],
                            marker_color=np.where(d["misalign"] >= 0, ORANGE, TEAL), name="Misalignment"))
    fig2.add_hrect(y0=-band, y1=band, fillcolor="rgba(255,255,255,0.05)", line_width=0)
    fig2.update_layout(title="Misalignment from PPP (%): above zero = ZAR undervalued, below zero = ZAR overvalued")
    fig2.update_yaxes(title="%")
    st.plotly_chart(layout(fig2, 320), width="stretch")

    share_under = (d["misalign"] > band).mean() * 100
    st.markdown(
        f"**Reading.** Over the window the rand sat in the undervalued zone in {share_under:.0f}% of months. "
        f"Average misalignment was {d['misalign'].mean():+.1f}%, with a maximum of {d['misalign'].max():+.1f}% "
        f"({d['misalign'].idxmax():%b %Y}) and a minimum of {d['misalign'].min():+.1f}% ({d['misalign'].idxmin():%b %Y}). "
        "Persistent deviations suggest that relative PPP only acts as a long-run anchor, because capital flows, "
        "commodity prices and risk sentiment move the rand far faster than price levels."
    )

# ================================================================== TAB 2
with tab2:
    dd = d.dropna(subset=["dS_yoy"])
    carry = d["carry_m"].dropna()
    idx = 100 * (1 + carry).cumprod()
    c12 = d["carry_12m"].dropna()
    ann_ret = ((1 + carry).prod() ** (12 / len(carry)) - 1) * 100 if len(carry) else np.nan
    vol = carry.std() * np.sqrt(12) * 100
    sharpe = ann_ret / vol if vol else np.nan
    hit = (carry > 0).mean() * 100
    uip_slope = np.polyfit(d.dropna(subset=["dS_fwd12"])["i_diff"], d.dropna(subset=["dS_fwd12"])["dS_fwd12"], 1)[0] \
        if d["dS_fwd12"].notna().sum() > 12 else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Yield differential", f"{d['i_diff'].iloc[-1]:+.2f} pp", "ZA T-bill minus US T-bill")
    kpi(c2, "Spot change (12m)", f"{dd['dS_yoy'].iloc[-1]:+.1f}%", "+ = ZAR depreciation")
    kpi(c3, "Carry index (start = 100)", f"{idx.iloc[-1]:.0f}", f"{idx.index[0]:%b %Y} to {idx.index[-1]:%b %Y}")
    kpi(c4, "Carry return p.a.", f"{ann_ret:+.1f}%", f"vol {vol:.1f}% | Sharpe {sharpe:.2f}")
    kpi(c5, "UIP slope (beta)", f"{uip_slope:.2f}", "UIP holds if beta = 1")
    st.write("")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=dd.index, y=dd["dS_yoy"], name="Annual spot change, % (+ = ZAR depreciation)",
                         marker_color=np.where(dd["dS_yoy"] >= 0, "rgba(232,73,8,0.80)", "rgba(52,211,153,0.80)")),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=dd.index, y=dd["i_diff"], name="Yield differential (i_ZA - i_US), pp",
                             line=dict(color="#f5f5f5", width=2.4)), secondary_y=True)
    fig.update_layout(title="Yield Differential vs Annual Spot Rate Appreciation / Depreciation")
    fig.update_yaxes(title_text="Spot change (%)", secondary_y=False)
    fig.update_yaxes(title_text="Yield differential (pp)", secondary_y=True, showgrid=False)
    st.plotly_chart(layout(fig, 450), width="stretch")

    colA, colB = st.columns(2)
    with colA:
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=idx.index, y=idx, name="Uncovered carry index", line=dict(color=VIOLET, width=2.6),
                                fill="tozeroy", fillcolor="rgba(167,139,250,0.14)"))
        f3.add_hline(y=100, line_dash="dot", line_color=GREY)
        f3.update_layout(title="Uncovered Carry Trade Profitability Index (start = 100)")
        st.plotly_chart(layout(f3, 380), width="stretch")
    with colB:
        u = d.dropna(subset=["dS_fwd12"])
        f4 = go.Figure()
        f4.add_trace(go.Scatter(x=u.index, y=u["uip_exp"], name="UIP expected ZAR depreciation (next 12m)",
                                line=dict(color=MINT, width=2.4)))
        f4.add_trace(go.Scatter(x=u.index, y=u["dS_fwd12"], name="Realised ZAR depreciation (next 12m)",
                                line=dict(color=ORANGE, width=2)))
        f4.update_layout(title="UIP Test: Expected vs Realised ZAR Depreciation")
        f4.update_yaxes(title="%")
        st.plotly_chart(layout(f4, 380), width="stretch")

    f5 = go.Figure()
    f5.add_trace(go.Scatter(x=d.index, y=d["fwd_prem"], name="CIP forward premium, % p.a.", line=dict(color=PINK, width=2.4)))
    f5.add_trace(go.Scatter(x=d.index, y=d["i_diff"], name="Yield differential, pp", line=dict(color="#f5f5f5", width=1.4, dash="dot")))
    f5.update_layout(title="Covered Interest Parity: CIP-implied 3m forward premium tracks the yield differential")
    st.plotly_chart(layout(f5, 300), width="stretch")

    st.markdown(
        f"**Reading.** The average yield pick-up was {d['i_diff'].mean():.2f} pp a year, while the rand depreciated "
        f"{dd['dS_yoy'].mean():.1f}% a year on average. Under UIP the high-yield currency should fall by the "
        f"yield gap, so carry profits should be zero. The 12-month carry trade was profitable in "
        f"{(c12 > 0).mean()*100:.0f}% of start months and the monthly-rolled strategy had a hit ratio of {hit:.0f}%. "
        "A UIP slope away from 1 points to the forward premium puzzle: the yield gap pays a risk premium that is "
        "lost in sharp sell-offs such as 2001, 2008, 2015-16 and 2020. Covered parity is shown through the "
        "theoretical forward, because FRED does not publish ZAR forward quotes."
    )

# ================================================================== TAB 3
with tab3:
    f = d.dropna(subset=["infl_diff", "i_diff"])
    b, a = np.polyfit(f["infl_diff"], f["i_diff"], 1)
    r = np.corrcoef(f["infl_diff"], f["i_diff"])[0, 1]
    holds = abs(b - 1) <= 0.3 and r ** 2 >= 0.3
    verdict = "IFE BROADLY HOLDS" if holds else "IFE ONLY PARTIALLY HOLDS"
    vcol = GREEN if holds else ORANGE

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    c1.markdown(
        f"<div class='kpi'><div class='lbl'>Diagnostic</div><div style='margin-top:8px'><span class='badge' "
        f"style='background:{vcol}22;color:{vcol};border:1.5px solid {vcol}'>{verdict}</span></div>"
        f"<div class='sub' style='margin-top:8px'>Rule: slope within 1 +/- 0.3 and R-squared of at least 0.30</div></div>",
        unsafe_allow_html=True,
    )
    kpi(c2, "Slope (beta)", f"{b:.2f}", "i diff on inflation diff")
    kpi(c3, "R-squared", f"{r**2:.2f}", f"correlation {r:.2f}")
    kpi(c4, "Real rate differential", f"{d['real_diff'].iloc[-1]:+.2f} pp", "latest, ZA minus US")
    st.write("")

    colA, colB = st.columns([1, 1.25])
    with colA:
        xs = np.linspace(f["infl_diff"].min(), f["infl_diff"].max(), 50)
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=f["infl_diff"], y=f["i_diff"], mode="markers", name="Monthly observation",
                                marker=dict(color=f.index.year, colorscale=[[0, "#4ea8ff"], [0.5, "#a78bfa"], [1, ORANGE]], size=7,
                                            opacity=0.85, colorbar=dict(title="Year", thickness=10)),
                                text=f.index.strftime("%b %Y"),
                                hovertemplate="%{text}<br>Inflation diff %{x:.2f}<br>Interest diff %{y:.2f}<extra></extra>"))
        sc.add_trace(go.Scatter(x=xs, y=a + b * xs, name=f"Fitted: y = {a:.2f} + {b:.2f}x", line=dict(color=MINT, width=2.6)))
        sc.add_trace(go.Scatter(x=xs, y=xs, name="IFE line (slope 1)", line=dict(color=GREY, dash="dot")))
        sc.update_layout(title="Inflation Differential vs Interest Rate Differential", hovermode="closest")
        sc.update_xaxes(title="Inflation differential, pp (pi_ZA - pi_US)")
        sc.update_yaxes(title="Interest differential, pp (i_ZA - i_US)")
        st.plotly_chart(layout(sc, 470), width="stretch")
    with colB:
        dl = make_subplots(specs=[[{"secondary_y": True}]])
        dl.add_trace(go.Scatter(x=f.index, y=f["i_diff"], name="Interest rate differential", line=dict(color=ORANGE, width=2.4)), secondary_y=False)
        dl.add_trace(go.Scatter(x=f.index, y=f["infl_diff"], name="Inflation differential", line=dict(color=TEAL, width=2)), secondary_y=True)
        dl.update_layout(title="Dual-Axis View Over Time")
        dl.update_yaxes(title_text="Interest diff (pp)", secondary_y=False)
        dl.update_yaxes(title_text="Inflation diff (pp)", secondary_y=True, showgrid=False)
        st.plotly_chart(layout(dl, 470), width="stretch")

    rd = go.Figure(go.Bar(x=f.index, y=f["real_diff"], marker_color=np.where(f["real_diff"] >= 0, VIOLET, ORANGE)))
    rd.update_layout(title="Real Interest Rate Differential (ZA real rate minus US real rate), pp")
    st.plotly_chart(layout(rd, 300), width="stretch")

    st.markdown(
        f"**Reading.** A slope of {b:.2f} against a theoretical value of 1, with R-squared of {r**2:.2f}, shows that "
        "nominal rate gaps only partly track inflation gaps. The real rate differential averaged "
        f"{f['real_diff'].mean():+.2f} pp, which means South African T-bills usually paid a real premium. This reflects "
        "the South African Reserve Bank's inflation-targeting stance (3 to 6% band) and a country risk premium, while "
        "US rates were held near zero after 2008 and 2020 regardless of inflation."
    )

# ================================================================== TAB 4
with tab4:
    st.markdown("**Compiled dataset (monthly, frequency matched, no missing values in the analysis window)**")
    show = full.loc[start:end, ["S", "CPI_ZA", "CPI_US", "i_ZA", "i_US", "pi_ZA", "pi_US", "S_ppp", "misalign",
                                "i_diff", "dS_yoy", "carry_m", "real_diff"]].round(4)
    st.dataframe(show, width="stretch", height=420)
    st.download_button("Download dataset (CSV)", show.to_csv().encode(), "zar_usd_parity_dataset.csv", "text/csv")
    st.markdown(
        """
| Variable | FRED series | Description | Unit |
|---|---|---|---|
| S | EXSFUS | South African Rand to US Dollar spot rate, monthly average | ZAR per USD |
| CPI_ZA | ZAFCPIALLMINMEI | South Africa CPI, all items (OECD) | Index 2015 = 100 |
| CPI_US | CPIAUCSL | US CPI for all urban consumers, seasonally adjusted | Index 1982-84 = 100 |
| i_ZA | INTGSTZAM193N | South Africa Treasury bill rate (IMF) | % p.a. |
| i_US | TB3MS | US 3-month Treasury bill, secondary market | % p.a. |
"""
    )
