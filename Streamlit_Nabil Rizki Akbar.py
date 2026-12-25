import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

DIR = Path(__file__).parent
st.set_page_config(page_title="Prediksi ISPA Kalbar", layout="wide")


@st.cache_data
def muat_data():
    return pd.read_excel(DIR / "Data Penelitian_Nabil Rizki Akbar.xlsx", sheet_name="Data_Bersih")


@st.cache_resource
def muat_model():
    model = xgb.XGBRegressor()
    model.load_model(DIR / "model_xgb.json")
    return model, json.loads((DIR / "model_meta.json").read_text())


df = muat_data()
model, meta = muat_model()
st.title("Prediksi Kasus ISPA Mingguan di Kalimantan Barat")
st.caption("Sumber data: SKDR, minggu 1-48 tahun 2026. Model: XGBoost (target rasio terhadap minggu lalu).")
tab0, tab1, tab2, tab3 = st.tabs(["Ringkasan", "Prediksi per wilayah", "Data historis", "Evaluasi model"])

def prediksi(wilayah):
    h = df[df.kabupaten_kota == wilayah].sort_values("minggu").reset_index(drop=True)
    k = h.kasus_ispa.to_numpy(dtype=float)
    x = {"kode_wilayah": meta["wilayah"].index(wilayah), "lag1": k[-1], "lag2": k[-2], "lag3": k[-3], "lag4": k[-4],
         "rata4": k[-4:].mean(), "selisih": k[-1] - k[-2]}
    lo, hi = np.array(meta["data_min"]), np.array(meta["data_max"])
    v = (np.array([x[f] for f in meta["fitur"]]) - lo) / np.where(hi > lo, hi - lo, 1)
    return k, int(h.minggu.iloc[-1]) + 1, k[-1] * float(np.exp(model.predict(pd.DataFrame([v], columns=meta["fitur"]))[0]))


fmt = lambda x: f"{x:,.0f}".replace(",", ".")
with tab0:
    st.subheader("Prediksi minggu depan, seluruh kabupaten/kota")
    baris = []
    for w in meta["wilayah"]:
        k, mg, pr = prediksi(w)
        baris.append({"Wilayah": w, "Kasus minggu terakhir": k[-1], "Prediksi": round(pr), "Selisih": round(pr - k[-1]),
                      "Perubahan (%)": round((pr / k[-1] - 1) * 100, 1)})
    rk = pd.DataFrame(baris).sort_values("Prediksi", ascending=False).reset_index(drop=True)
    a, b, c = st.columns(3)
    a.metric(f"Total prediksi minggu ke-{mg}", fmt(rk.Prediksi.sum()), f"{rk.Prediksi.sum() - rk['Kasus minggu terakhir'].sum():+.0f} dari minggu terakhir", delta_color="inverse")
    b.metric("Wilayah prediksi tertinggi", rk.Wilayah[0])
    c.metric("Rata-rata kesalahan model (MAE)", f"±{meta['mae']:.0f} kasus per wilayah")
    st.bar_chart(rk.set_index("Wilayah")[["Kasus minggu terakhir", "Prediksi"]], stack=False)
    st.dataframe(rk, hide_index=True, use_container_width=True)
    st.caption("Prediksi satu minggu ke depan. Pada pengujian, tebakan 'sama dengan minggu lalu' lebih akurat daripada model ini (lihat tab Evaluasi model), jadi gunakan sebagai pembanding, bukan satu-satunya dasar keputusan.")

with tab1:
    wilayah = st.selectbox("Kabupaten/Kota", meta["wilayah"], index=meta["wilayah"].index("Kota Pontianak"))
    k, minggu, hasil = prediksi(wilayah)
    st.subheader(f"Prediksi minggu ke-{minggu}")
    a, b, c = st.columns(3)
    a.metric("Prediksi kasus ISPA", fmt(hasil), f"{hasil - k[-1]:+.0f} dari minggu terakhir", delta_color="inverse")
    b.metric("Kasus minggu terakhir (aktual)", fmt(k[-1]))
    c.metric("Rata-rata kesalahan model (MAE, data uji)", f"±{meta['mae']:.0f} kasus")
    st.write("Rentang perkiraan (prediksi ± MAE):", f"{fmt(max(hasil - meta['mae'], 0))} sampai {fmt(hasil + meta['mae'])} kasus")
    st.line_chart(pd.Series(k[-12:], index=range(minggu - 12, minggu), name="Kasus aktual 12 minggu terakhir"))

with tab2:
    pilih = st.selectbox("Wilayah", meta["wilayah"], key="hist")
    h2 = df[df.kabupaten_kota == pilih].set_index("minggu")
    st.line_chart(h2["kasus_ispa"])
    st.dataframe(h2.reset_index()[["kabupaten_kota", "tahun", "minggu", "kasus_ispa"]], hide_index=True)

with tab3:
    st.write("Hasil pada data uji (minggu 37-48)")
    st.dataframe(pd.DataFrame(meta["metrik"]).T.round(3))
    for f, cap in [("aktual_prediksi.png", "Aktual vs prediksi"), ("importance.png", "Feature importance")]:
        st.image(str(DIR / "gambar" / f), caption=cap)
