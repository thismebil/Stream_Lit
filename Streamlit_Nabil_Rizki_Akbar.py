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
    return pd.read_excel(next(DIR.glob("Data Penelitian*.xlsx")), sheet_name="Data_Bersih")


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


# Koordinat perkiraan pusat kota/ibu kota tiap kabupaten/kota (untuk peta)
KOORDINAT = {
    "Kab. Bengkayang": (0.8267, 109.4783), "Kab. Kapuas Hulu": (0.8350, 112.9333),
    "Kab. Kayong Utara": (-1.2400, 109.9900), "Kab. Ketapang": (-1.8317, 109.9833),
    "Kab. Kubu Raya": (-0.0830, 109.4000), "Kab. Landak": (0.4000, 109.9333),
    "Kab. Melawi": (-0.3333, 111.7333), "Kab. Mempawah": (0.3667, 109.0833),
    "Kab. Sambas": (1.3667, 109.3000), "Kab. Sanggau": (0.1333, 110.6000),
    "Kab. Sekadau": (0.0000, 110.9500), "Kab. Sintang": (0.0667, 111.4833),
    "Kota Pontianak": (-0.0263, 109.3425), "Kota Singkawang": (0.9000, 108.9833),
}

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
    st.subheader("Peta prediksi kasus per kabupaten/kota")
    peta = rk.copy()
    peta["lat"] = peta.Wilayah.map(lambda w: KOORDINAT[w][0])
    peta["lon"] = peta.Wilayah.map(lambda w: KOORDINAT[w][1])
    peta["ukuran"] = np.sqrt(peta.Prediksi) * 700  # makin besar lingkaran, makin banyak prediksi kasus
    def risiko(w, v):
        q1, q2 = meta["batas"][w]
        return "Rendah" if v < q1 else ("Sedang" if v < q2 else "Tinggi")
    peta["Risiko"] = [risiko(w, v) for w, v in zip(peta.Wilayah, peta.Prediksi)]
    peta["warna"] = peta.Risiko.map({"Rendah": "#2e7d3299", "Sedang": "#f9a82599", "Tinggi": "#c6282899"})
    import pydeck as pdk
    warna_rgb = {"Rendah": [46, 125, 50, 190], "Sedang": [249, 168, 37, 190], "Tinggi": [198, 40, 40, 190]}
    peta["rgba"] = peta.Risiko.map(warna_rgb)
    lapisan = pdk.Layer("ScatterplotLayer", data=peta, get_position="[lon, lat]", get_radius="ukuran",
                        get_fill_color="rgba", pickable=True, auto_highlight=True)
    tooltip = {"html": "<b>{Wilayah}</b><br/>Prediksi: {Prediksi} kasus<br/>Kasus minggu terakhir: {Kasus minggu terakhir}<br/>Perubahan: {Selisih} kasus<br/>Risiko: {Risiko}",
               "style": {"backgroundColor": "white", "color": "black"}}
    st.pydeck_chart(pdk.Deck(layers=[lapisan], tooltip=tooltip,
                             initial_view_state=pdk.ViewState(latitude=0.3, longitude=110.6, zoom=5.6)))
    st.caption("Warna = tingkat risiko prediksi dibandingkan riwayat wilayahnya sendiri: hijau Rendah (di bawah persentil 33), kuning Sedang, merah Tinggi (di atas persentil 66). Ukuran lingkaran = jumlah prediksi kasus. Arahkan kursor (atau ketuk di HP) ke lingkaran untuk melihat jumlah kasusnya.")
    st.dataframe(peta[["Wilayah", "Prediksi", "Risiko"]], hide_index=True, use_container_width=True)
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
    for f, cap in [("aktual_prediksi.png", "Aktual vs prediksi (total 14 wilayah)"),
                   ("mae_wilayah.png", "Kesalahan (MAE) per wilayah: model vs tebakan 'sama dengan minggu lalu'"),
                   ("rolling.png", "Validasi rolling origin: model dilatih ulang pada 6 batas waktu, diuji 4 minggu berikutnya"),
                   ("risiko.png", "Ketepatan tingkat risiko (Rendah/Sedang/Tinggi) pada data uji"),
                   ("importance.png", "Feature importance")]:
        st.image(str(DIR / "gambar" / f), caption=cap)
