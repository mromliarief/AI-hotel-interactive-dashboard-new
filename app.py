!pip install hijridate==2.3.0

from hijridate import Gregorian
# import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
# from hijri_converter import Gregorian
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import os
import tempfile
from google import genai
from google.genai import types

# --- Konfigurasi ---
DATA_PATH = "REVENUE Hotel X - Updated - 2025.xlsx"
COVID_START, COVID_END = "2020-03-01", "2021-12-31"
HORIZON_MAX = 12
N_FOLDS, FOLD_SIZE = 4, 6
GEMINI_MODEL = "gemini-3.5-flash-lite"

# --- 1. Load Data ---
REQUIRED = ["DATE", "ROOMSOLD", "AVGROOMRATE", "REVPAR", "ROOMREV", "OCCUPANCY"]
raw = pd.read_excel(DATA_PATH)
raw.columns = [c.strip().upper() for c in raw.columns]
df = raw[REQUIRED].copy()
df["DATE"] = pd.to_datetime(df["DATE"]) + pd.offsets.MonthEnd(0)
df = df.sort_values("DATE").reset_index(drop=True)
df["DAYS"] = df["DATE"].dt.days_in_month
_rooms = df["ROOMREV"] / df["REVPAR"] / df["DAYS"]
df["ROOMS"] = _rooms.rolling(5, center=True, min_periods=1).median().round().astype(int)
df["AVN"] = df["ROOMS"] * df["DAYS"]
NOTES = [
    "Kapasitas kamar berubah menjadi 153 pada Jan 2019 (sebelumnya 126). Model memakai AVN (kamar x hari) sebagai fitur.",
    "Konsistensi ROOMREV = ROOMSOLD x ADR: deviasi maksimum 0.31%.",
    "Tahun [2025] memiliki ADR/RevPAR/ROOMREV berdesimal (kemungkinan hasil hitung ulang). Pastikan angka ini sudah final.",
    f"Data: {df.DATE.min():%b %Y} s/d {df.DATE.max():%b %Y} ({len(df)} bulan). Periode COVID ditandai {COVID_START[:7]} s/d {COVID_END[:7]}."
]

# --- 2. Fitur & Model ---
def hijri_counts(month_end):
    ram = leb = 0
    for d in pd.date_range(month_end.replace(day=1), month_end):
        h = Gregorian(d.year, d.month, d.day).to_hijri()
        ram += int(h.month == 9)
        leb += int(h.month == 10 and h.day <= 7)
    return ram, leb

def make_frame(df, horizon=HORIZON_MAX):
    last = df["DATE"].max()
    dates = pd.date_range(df["DATE"].min(), last + pd.offsets.MonthEnd(horizon), freq="ME")
    f = pd.DataFrame({"DATE": dates}).merge(df[["DATE", "ROOMREV", "ROOMS"]], on="DATE", how="left")
    f["ROOMS"] = f["ROOMS"].ffill()
    f["Y"] = f["ROOMREV"] / 1e6
    m = f["DATE"].dt.month
    f["MS"], f["MC"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    f["AVN"] = f["ROOMS"] * f["DATE"].dt.days_in_month
    f[["RAM", "LEB"]] = [hijri_counts(d) for d in f["DATE"]]
    f["COVID"] = f["DATE"].between(COVID_START, COVID_END).astype(int)
    f["LAG12"] = f["Y"].shift(12)
    f["LAG12_COVID"] = f["COVID"].shift(12)
    f["IS_FORECAST"] = f["DATE"] > last
    return f

FEATURES = ["MS", "MC", "AVN", "RAM", "LEB", "COVID", "LAG12", "LAG12_COVID"]
frame = make_frame(df)
data = frame[~frame.IS_FORECAST].dropna(subset=["LAG12"]).reset_index(drop=True)
future = frame[frame.IS_FORECAST].reset_index(drop=True)

MODELS = ["Decision Tree (baseline)", "XGBoost", "Neural Network (Backpropagation)"]
BEST_MODEL = "Neural Network (Backpropagation)"

METRICS = pd.DataFrame([
    {"Model": "Neural Network (Backpropagation)", "MAPE (%)": 10.5, "MAE (Rp juta)": 110, "RMSE (Rp juta)": 142},
    {"Model": "Seasonal Naive (pembanding)", "MAPE (%)": 11.3, "MAE (Rp juta)": 116, "RMSE (Rp juta)": 145},
    {"Model": "XGBoost", "MAPE (%)": 14.2, "MAE (Rp juta)": 144, "RMSE (Rp juta)": 174},
    {"Model": "Decision Tree (baseline)", "MAPE (%)": 17.2, "MAE (Rp juta)": 168, "RMSE (Rp juta)": 210}
])

BEST = {
    "Decision Tree (baseline)": {'max_depth': 2, 'min_samples_leaf': 5},
    "XGBoost": {'learning_rate': 0.1, 'max_depth': 2, 'n_estimators': 400},
    "Neural Network (Backpropagation)": {'alpha': 0.1, 'hidden_layer_sizes': (8,)}
}

def build(name, **p):
    if name == MODELS[0]:
        return DecisionTreeRegressor(random_state=0, **p)
    if name == MODELS[1]:
        return XGBRegressor(random_state=0, n_jobs=1, subsample=0.8, **p)
    return VotingRegressor([(f"mlp{s}", TransformedTargetRegressor(
        make_pipeline(StandardScaler(), MLPRegressor(solver="lbfgs", max_iter=5000, random_state=s, **p)),
        transformer=StandardScaler())) for s in range(5)])

test_start = len(data) - N_FOLDS * FOLD_SIZE
def walk_forward(name, params):
    out = []
    for k in range(N_FOLDS):
        a = test_start + k * FOLD_SIZE
        tr, te = data.iloc[:a], data.iloc[a:a + FOLD_SIZE]
        m = build(name, **params).fit(tr[FEATURES], tr["Y"])
        out.append(te[["DATE", "Y"]].assign(PRED=m.predict(te[FEATURES])))
    return pd.concat(out, ignore_index=True)

OOF = {n: walk_forward(n, BEST[n]) for n in MODELS}
OOF["Seasonal Naive (pembanding)"] = data.iloc[test_start:][["DATE", "Y"]].assign(PRED=data.iloc[test_start:]["LAG12"].values).reset_index(drop=True)

FINAL, FC, IMPORTANCE = {}, {}, {}
for n in MODELS:
    FINAL[n] = build(n, **BEST[n]).fit(data[FEATURES], data["Y"])
    ratio = OOF[n]["Y"] / OOF[n]["PRED"]
    lo_q, hi_q = np.quantile(ratio, [0.10, 0.90])
    pred = np.clip(FINAL[n].predict(future[FEATURES]), 0, None)
    FC[n] = pd.DataFrame({"DATE": future["DATE"], "PRED": pred, "LO": pred * min(lo_q, 1), "HI": pred * max(hi_q, 1)})
    imp = permutation_importance(FINAL[n], data[FEATURES], data["Y"], scoring="neg_mean_absolute_error", n_repeats=20, random_state=0).importances_mean
    IMPORTANCE[n] = pd.Series(imp, index=FEATURES).clip(lower=0).sort_values()

# --- 3. Dashboard Helper Functions ---
def idr(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")

def pct(x, d=1):
    return f"{x:+.{d}f}".replace(".", ",") + "%"

def block(i):
    n = len(df)
    b = df.iloc[n - 12 * (i + 1): n - 12 * i]
    rev, sold, avn = b.ROOMREV.sum(), b.ROOMSOLD.sum(), b.AVN.sum()
    return {"label": f"{b.DATE.iloc[0]:%b %Y}–{b.DATE.iloc[-1]:%b %Y}", "REV": rev / 1e6, "SOLD": sold, "ADR": rev / sold, "OCC": sold / avn * 100, "REVPAR": rev / avn}

def kpi_table():
    a, b = block(0), block(1)
    rows = [("Revenue kamar (Rp juta)", "REV", 0), ("Kamar terjual", "SOLD", 0), ("ADR (Rp)", "ADR", 0), ("Okupansi (%)", "OCC", 1), ("RevPAR (Rp)", "REVPAR", 0)]
    out = []
    for lab, k, d in rows:
        out.append({"Metrik": lab, a["label"]: round(a[k], d), b["label"]: round(b[k], d), "Perubahan": f"{(a[k] / b[k] - 1) * 100:+.1f}%" if k != "OCC" else f"{a[k] - b[k]:+.1f} poin"})
    return pd.DataFrame(out)

def price_volume_table():
    rows = []
    for i in range(len(df) // 12 - 1, 0, -1):
        b0, b1 = block(i), block(i - 1)
        vol = (b1["SOLD"] - b0["SOLD"]) * b0["ADR"] / 1e6
        price = (b1["ADR"] - b0["ADR"]) * b1["SOLD"] / 1e6
        rows.append({"Periode": b1["label"], "Revenue (Rp juta)": round(b1["REV"]), "Δ Revenue": round(b1["REV"] - b0["REV"]), "Efek Volume": round(vol), "Efek Harga (ADR)": round(price), "ADR (Rp)": round(b1["ADR"]), "Okupansi (%)": round(b1["OCC"], 1)})
    return pd.DataFrame(rows)

METRIC_COLS = {"Revenue kamar (Rp)": "ROOMREV", "RevPAR (Rp)": "REVPAR", "ADR (Rp)": "AVGROOMRATE", "Okupansi (%)": "OCCUPANCY", "Kamar terjual": "ROOMSOLD"}

def add_covid(fig):
    fig.add_vrect(x0=COVID_START, x1=COVID_END, fillcolor="grey", opacity=0.12, line_width=0, annotation_text="COVID", annotation_position="top left")
    return fig

def fig_trend(metric, hide_covid):
    col = METRIC_COLS[metric]
    d = df.copy()
    if hide_covid:
        d.loc[d.DATE.between(COVID_START, COVID_END), col] = np.nan
    fig = go.Figure()
    fig.add_scatter(x=d.DATE, y=d[col], mode="lines+markers", name="Bulanan")
    fig.add_scatter(x=d.DATE, y=d[col].rolling(12, min_periods=12).mean(), name="Rata-rata 12 bulan", line=dict(dash="dash"))
    fig.update_layout(title=f"Tren {metric}", hovermode="x unified", height=400, margin=dict(t=50, b=30))
    return add_covid(fig)

def fig_heatmap(metric, hide_covid):
    col = METRIC_COLS[metric]
    d = df.copy()
    if hide_covid:
        d.loc[d.DATE.between(COVID_START, COVID_END), col] = np.nan
    p = d.pivot_table(index=d.DATE.dt.year, columns=d.DATE.dt.month, values=col)
    names = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    p = p.reindex(columns=range(1, 13))
    fig = go.Figure(go.Heatmap(z=p.values, x=names, y=p.index.astype(str), colorscale="YlGnBu", hoverongaps=False, colorbar=dict(title=metric.split("(")[0])))
    fig.update_layout(title=f"Pola musiman: {metric}", height=380, margin=dict(t=50, b=30), yaxis=dict(autorange="reversed"))
    return fig

def fig_pv():
    t = price_volume_table()
    fig = go.Figure()
    fig.add_bar(x=t["Periode"], y=t["Efek Volume"], name="Efek Volume (kamar terjual)")
    fig.add_bar(x=t["Periode"], y=t["Efek Harga (ADR)"], name="Efek Harga (ADR)")
    fig.update_layout(barmode="relative", title="Sumber perubahan revenue antar periode 12 bulan (Rp juta)", height=380, margin=dict(t=50, b=30))
    return fig

def fig_forecast(model, h):
    hist, f = frame[~frame.IS_FORECAST], FC[model].head(h)
    fig = go.Figure()
    fig.add_scatter(x=hist.DATE, y=hist.Y, mode="lines+markers", name="Aktual")
    fig.add_scatter(x=f.DATE, y=f.HI, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f.DATE, y=f.LO, fill="tonexty", line=dict(width=0), fillcolor="rgba(255,127,14,0.25)", name="Rentang 80%")
    fig.add_scatter(x=f.DATE, y=f.PRED, mode="lines+markers", name="Forecast", line=dict(dash="dash", color="#ff7f0e"))
    fig.update_layout(title=f"Revenue kamar: aktual & forecast ({model})", yaxis_title="Rp juta", hovermode="x unified", height=420, margin=dict(t=50, b=30))
    return add_covid(fig)

def fig_backtest(model):
    fig = go.Figure()
    o, nv = OOF[model], OOF["Seasonal Naive (pembanding)"]
    fig.add_scatter(x=o.DATE, y=o.Y, mode="lines+markers", name="Aktual")
    fig.add_scatter(x=o.DATE, y=o.PRED, mode="lines+markers", name=model)
    fig.add_scatter(x=nv.DATE, y=nv.PRED, mode="lines", name="Seasonal Naive", line=dict(dash="dot", color="grey"))
    fig.update_layout(title="Backtest walk-forward: prediksi vs aktual", yaxis_title="Rp juta", height=360, margin=dict(t=50, b=30), hovermode="x unified")
    return fig

FEATURE_LABEL = {"MS": "Bulan (sin)", "MC": "Bulan (cos)", "AVN": "Kapasitas (kamar x hari)", "RAM": "Hari Ramadan", "LEB": "Hari Lebaran (1-7 Syawal)", "COVID": "Periode COVID", "LAG12": "Revenue bulan sama tahun lalu", "LAG12_COVID": "Tahun lalu = periode COVID"}

def fig_importance(model):
    s = IMPORTANCE[model]
    fig = go.Figure(go.Bar(x=s.values, y=[FEATURE_LABEL[i] for i in s.index], orientation="h"))
    fig.update_layout(title="Pengaruh fitur (permutation importance)", height=360, margin=dict(t=50, b=30, l=200))
    return fig

def forecast_table(model, h):
    f = FC[model].head(h)
    return pd.DataFrame({"Bulan": f.DATE.dt.strftime("%b %Y"), "Forecast (Rp juta)": f.PRED.round(0), "Batas bawah 80%": f.LO.round(0), "Batas atas 80%": f.HI.round(0)})

def headline(model, h):
    f = FC[model].head(h)
    tot = f.PRED.sum()
    prev = future["LAG12"].head(h).sum()
    mt = METRICS.set_index("Model")["MAPE (%)"]
    mape, naive = mt[model], mt["Seasonal Naive (pembanding)"]
    verdict = "lebih baik dari" if mape < naive else "belum mengalahkan"
    return (f"**Total forecast {h} bulan ({f.DATE.iloc[0]:%b %Y}–{f.DATE.iloc[-1]:%b %Y}): Rp {idr(tot / 1000, 2)} miliar** "
            f"(rentang 80%: Rp {idr(f.LO.sum() / 1000, 2)}–{idr(f.HI.sum() / 1000, 2)} miliar), "
            f"{pct((tot / prev - 1) * 100)} dibanding periode yang sama tahun sebelumnya."
            f"Akurasi backtest {model}: MAPE {idr(mape)}% ({verdict} Seasonal Naive {idr(naive)}%).")

def to_csv(model, h):
    path = os.path.join(tempfile.gettempdir(), f"forecast_{model.split()[0].lower()}_{h}bln.csv")
    forecast_table(model, h).to_csv(path, index=False)
    return path

def scenario(model, h, d_adr, d_occ):
    f, fu = FC[model].head(h), future.head(h)
    base = block(0)
    adr0 = base["ADR"]
    sold0 = f.PRED.values * 1e6 / adr0
    occ0 = sold0 / fu.AVN.values * 100
    adr1 = adr0 * (1 + d_adr / 100)
    occ1 = np.clip(occ0 + d_occ, 0, 100)
    rev1 = occ1 / 100 * fu.AVN.values * adr1 / 1e6
    t = pd.DataFrame({"Bulan": f.DATE.dt.strftime("%b %Y"), "Okupansi dasar (%)": occ0.round(1), "Okupansi skenario (%)": occ1.round(1), "ADR dasar (Rp)": round(adr0), "ADR skenario (Rp)": round(adr1), "Revenue dasar (Rp juta)": f.PRED.round(0).values, "Revenue skenario (Rp juta)": rev1.round(0), "Selisih (Rp juta)": (rev1 - f.PRED.values).round(0)})
    fig = go.Figure()
    fig.add_bar(x=t["Bulan"], y=t["Revenue dasar (Rp juta)"], name="Dasar")
    fig.add_bar(x=t["Bulan"], y=t["Revenue skenario (Rp juta)"], name="Skenario")
    fig.update_layout(barmode="group", title="Revenue: dasar vs skenario (Rp juta)", height=380, margin=dict(t=50, b=30))
    tot0, tot1 = f.PRED.sum(), rev1.sum()
    occ_avg = occ0.mean()
    need = occ_avg * (1 / (1 + d_adr / 100) - 1) if d_adr != 0 else 0
    be = (f"Titik impas: dengan ADR {pct(d_adr)}, revenue tetap sama bila okupansi berubah {need:+.1f} poin "
          f"(dari rata-rata dasar {occ_avg:.1f}%)." if d_adr != 0 else "")
    txt = (f"**Total skenario: Rp {idr(tot1 / 1000, 2)} miliar vs dasar Rp {idr(tot0 / 1000, 2)} miliar "
           f"({pct((tot1 / tot0 - 1) * 100)}, selisih Rp {idr((tot1 - tot0) / 1000, 2)} miliar).**{be}"
           f"*Asumsi: ADR dasar = ADR 12 bulan terakhir (Rp {idr(adr0, 0)}); okupansi dasar diturunkan dari forecast revenue."
           f"Skenario ini murni hitungan harga x volume, tidak memodelkan elastisitas permintaan.*")
    return t, fig, txt

# --- 4. Gemini Narrative Integration ---
def build_context(model, h):
    a, b = block(0), block(1)
    pv = price_volume_table().tail(2).to_string(index=False)
    m = METRICS.to_string(index=False)
    return (f"Hotel X ({int(df.ROOMS.iloc[-1])} kamar). Data aktual {df.DATE.min():%b %Y}-{df.DATE.max():%b %Y}."
            f"KPI 12 bulan terakhir ({a['label']}) vs sebelumnya ({b['label']}):{kpi_table().to_string(index=False)}"
            f"Dekomposisi perubahan revenue (efek volume vs harga), 2 periode terakhir:{pv}"
            f"Forecast model {model} ({h} bulan):{forecast_table(model, h).to_string(index=False)}"
            f"Akurasi backtest (24 bulan terakhir):{m}"
            "Konteks: periode COVID (Mar 2020-Des 2021) abnormal; Ramadan/Lebaran menekan okupansi; "
            "Mei, Jul, Okt-Des umumnya bulan kuat. Forecast bersifat statistik.")

def narrate(model, h, key):
    if not key:
        return "Harap masukkan API Key Gemini Anda di kotak input di bawah ini."
    prompt = ("Anda analis revenue management hotel. Berdasarkan data di bawah, tulis dalam Bahasa Indonesia (maks. 250 kata) untuk General Manager:"
              "1) Ringkasan kinerja dan outlook, 2) Risiko utama (sebutkan keterbatasan akurasi bila MAPE tinggi), "
              "3) 3-5 rekomendasi aksi konkret per bulan/periode (harga, promo, channel)."
              "Gunakan HANYA angka yang tersedia; jangan mengarang data atau penyebab yang tidak ada di data." + build_context(model, h))
    try:
        client = genai.Client(api_key=key)
        r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt,
                                           config=types.GenerateContentConfig(temperature=0.3))
        return r.text or "Gemini tidak mengembalikan teks (kemungkinan diblokir filter). Coba ulangi."
    except Exception as e:
        return f"Gagal memanggil Gemini ({GEMINI_MODEL}): {e}"

# --- 5. Gradio Blocks Interface ---
# with gr.Blocks(title="Dashboard Revenue Hotel Premio Surabaya") as demo:
#     gr.Markdown("# Dashboard Revenue Hotel Premio Surabaya") 
#     gr.Markdown("Analisis historis, prediksi revenue, skenario, dan narasi Gemini.")
#     with gr.Row():
#         model_dd = gr.Dropdown(MODELS, value=BEST_MODEL, label="Model prediksi (default: MAPE backtest terendah)", scale=2)
#         h_sl = gr.Slider(1, HORIZON_MAX, value=HORIZON_MAX, step=1, label="Horizon forecast (bulan)", scale=2)

#     with gr.Tabs():
#         with gr.Tab("Ringkasan"):
#             kpi_df = gr.Dataframe(value=kpi_table(), label="KPI 12 bulan terakhir vs 12 bulan sebelumnya", interactive=False)
#             head_md = gr.Markdown()
#             sum_plot = gr.Plot()
#             with gr.Accordion("Catatan kualitas data", open=False):
#                 gr.Markdown("".join("- " + n for n in NOTES))

#         with gr.Tab("Eksplorasi"):
#             with gr.Row():
#                 met_dd = gr.Dropdown(list(METRIC_COLS), value="Okupansi (%)", label="Metrik")
#                 covid_cb = gr.Checkbox(value=False, label="Sembunyikan periode COVID")
#             trend_plot, heat_plot = gr.Plot(), gr.Plot()
#             gr.Markdown("### Sumber perubahan revenue: harga (ADR) vs volume (kamar terjual)")
#             pv_plot = gr.Plot(value=fig_pv())
#             gr.Dataframe(value=price_volume_table(), interactive=False)

#         with gr.Tab("Forecast & Evaluasi"):
#             fc_df = gr.Dataframe(label="Tabel forecast", interactive=False)
#             dl = gr.DownloadButton("⬇Unduh forecast (CSV)")
#             gr.Markdown("### Akurasi model (backtest walk-forward, 24 bulan terakhir)")
#             gr.Dataframe(value=METRICS, interactive=False)
#             bt_plot, imp_plot = gr.Plot(), gr.Plot()

#         with gr.Tab("Skenario What-If"):
#             with gr.Row():
#                 s_adr = gr.Slider(-20, 20, value=5, step=1, label="Perubahan ADR (%)")
#                 s_occ = gr.Slider(-20, 20, value=-2, step=1, label="Perubahan okupansi (poin %)")
#             sc_md = gr.Markdown()
#             sc_plot = gr.Plot()
#             sc_df = gr.Dataframe(interactive=False)

#         with gr.Tab("Insight Gemini"):
#             gr.Markdown(f"Narasi otomatis dari hasil forecast & KPI di atas (model: `{GEMINI_MODEL}`).")
#             gem_key = gr.Textbox(label="Masukkan GEMINI_API_KEY Anda", type="password")
#             nar_btn = gr.Button("Buat narasi", variant="primary")
#             nar_md = gr.Markdown()

#     def refresh_forecast(model, h):
#         h = int(h)
#         return (headline(model, h), fig_forecast(model, h), forecast_table(model, h), to_csv(model, h),
#                 fig_backtest(model), fig_importance(model))

#     def refresh_explore(metric, hide):
#         return fig_trend(metric, hide), fig_heatmap(metric, hide)

#     def refresh_scenario(model, h, a, o):
#         t, fig, txt = scenario(model, int(h), a, o)
#         return txt, fig, t

#     fc_outs = [head_md, sum_plot, fc_df, dl, bt_plot, imp_plot]
#     gr.on(triggers=[demo.load, model_dd.change, h_sl.change], fn=refresh_forecast, inputs=[model_dd, h_sl], outputs=fc_outs)
#     gr.on(triggers=[demo.load, met_dd.change, covid_cb.change], fn=refresh_explore, inputs=[met_dd, covid_cb], outputs=[trend_plot, heat_plot])
#     gr.on(triggers=[demo.load, model_dd.change, h_sl.change, s_adr.change, s_occ.change], fn=refresh_scenario,
#           inputs=[model_dd, h_sl, s_adr, s_occ], outputs=[sc_md, sc_plot, sc_df])
#     nar_btn.click(narrate, inputs=[model_dd, h_sl, gem_key], outputs=nar_md)

# if __name__ == '__main__':
#     demo.launch()
