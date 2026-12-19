import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

from heart_utils import CAT_COLS, CODES, FEATURES, LABELS, NUM_COLS, TARGET  # noqa: F401  (heart_utils dibutuhkan untuk memuat model)

BASE = Path(__file__).parent
STATUS = {0: "No disease", 1: "Heart disease"}
PINK, TEAL, ROSE_DARK = "#e0457b", "#2bb5a0", "#c2185b"
COLOR = {"No disease": TEAL, "Heart disease": PINK}
px.defaults.color_discrete_sequence = [PINK, TEAL, "#f48fb1", "#80cbc4", "#ad1457", "#4db6ac"]

st.set_page_config(page_title="Dashboard Penyakit Jantung", page_icon="🩷", layout="wide")

st.markdown(
    "<style>h1, h2, h3 {color: #c2185b;} "
    "[data-testid=\"stMetricValue\"] {color: #e0457b;} "
    "[data-testid=\"stSidebar\"] {border-right: 2px solid #f8bbd0;}</style>",
    unsafe_allow_html=True)


# ------------------------------------------------------------------ MUAT DATA
@st.cache_resource
def load_model():
    return joblib.load(BASE / "model" / "model_terbaik.joblib")


@st.cache_data
def load_meta():
    return json.load(open(BASE / "model" / "metrics.json"))


@st.cache_data
def load_data():
    d = pd.read_excel(BASE / "output" / "heart_disease_clean.xlsx", sheet_name="data_bersih")
    for c in CAT_COLS:
        d[c] = d[c].astype(object)
    d["status"] = d[TARGET].map(STATUS)
    return d


model, meta, df = load_model(), load_meta(), load_data()
best_name = meta["best_name"]
test_df = pd.DataFrame(meta["test"]).set_index("model")
cv_df = pd.DataFrame(meta["cv"]).set_index("model")
nested_df = pd.DataFrame(meta["nested"]).set_index("model") if meta.get("nested") else None
thr_df = pd.DataFrame(meta["threshold"])

st.sidebar.title("🩷 Dashboard Jantung")
page = st.sidebar.radio("Menu", ["Beranda", "Prediksi", "Eksplorasi Data", "Performa Model",
                                  "Interpretasi Model", "Ambang Keputusan"])
st.sidebar.caption(f"Model aktif: **{best_name}**")
st.sidebar.caption("Final Project Data Mining dan Visualisasi")


def pct(x):
    return f"{x:.1%}"


# ------------------------------------------------------------------ BERANDA
if page == "Beranda":
    st.title("Prediksi Penyakit Jantung dengan Data Mining")
    st.write("Aplikasi ini memprediksi kemungkinan seseorang memiliki penyakit jantung dari parameter "
             "klinis. Data: Heart Attack Analysis & Prediction (turunan UCI Cleveland Heart Disease).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pasien (bersih)", len(df))
    c2.metric("Jumlah fitur", len(FEATURES))
    c3.metric("Proporsi penyakit jantung", pct(df[TARGET].mean()))
    c4.metric("AUC model (data uji)", f"{test_df.loc[best_name, 'roc_auc']:.3f}")

    st.subheader("Alur analisis")
    st.markdown(
        "1. Audit data dan koreksi label (kolom `output` pada file Kaggle bernilai **terbalik**: 1 = tidak sakit)\n"
        "2. Pembersihan: hapus duplikat, nilai tidak valid (`caa = 4`, `thall = 0`) menjadi NaN; imputasi dan scaling di dalam pipeline (tanpa kebocoran data)\n"
        "3. Seleksi fitur **Mutual Information** pada variabel asli; jumlah variabel dipilih lewat cross-validation\n"
        "4. Empat model (Random Forest, KNN, Naive Bayes, SVM) memakai variabel terpilih yang sama, GridSearchCV 5-fold, "
        "evaluasi data uji + nested cross-validation\n"
        "5. Interpretasi (permutation importance) dan analisis ambang keputusan")
    st.warning("Aplikasi ini untuk keperluan akademik dan **bukan pengganti diagnosis dokter**.")


# ------------------------------------------------------------------ PREDIKSI
elif page == "Prediksi":
    st.title("Prediksi Risiko Penyakit Jantung")
    thr = st.slider("Ambang keputusan (probabilitas minimal untuk diprediksi sakit)", 0.2, 0.7, 0.5, 0.05,
                    help="Ambang lebih rendah = lebih sensitif (lebih sedikit pasien sakit terlewat) "
                         "tetapi lebih banyak alarm palsu. Lihat menu Ambang Keputusan.")

    with st.form("form_prediksi"):
        a, b, c = st.columns(3)
        with a:
            age = st.slider(LABELS["age"], 25, 80, 54)
            sex = st.selectbox(LABELS["sex"], list(CODES["sex"].values()))
            chest_pain = st.selectbox(LABELS["chest_pain"], list(CODES["chest_pain"].values()))
            resting_bp = st.slider(LABELS["resting_bp"] + " (mmHg)", 90, 200, 130)
            cholesterol = st.slider(LABELS["cholesterol"] + " (mg/dl)", 120, 570, 245)
        with b:
            fasting_bs = st.selectbox(LABELS["fasting_bs"], list(CODES["fasting_bs"].values()))
            rest_ecg = st.selectbox(LABELS["rest_ecg"], list(CODES["rest_ecg"].values()))
            max_hr = st.slider(LABELS["max_hr"], 70, 205, 150)
            exercise_angina = st.selectbox(LABELS["exercise_angina"], list(CODES["exercise_angina"].values()))
        with c:
            st_depression = st.slider(LABELS["st_depression"], 0.0, 6.5, 1.0, 0.1)
            slope = st.selectbox(LABELS["slope"], list(CODES["slope"].values()))
            num_major_vessels = st.selectbox(LABELS["num_major_vessels"], [0, 1, 2, 3])
            thalassemia = st.selectbox(LABELS["thalassemia"], list(CODES["thalassemia"].values()))
        submit = st.form_submit_button("Prediksi", type="primary")

    if submit:
        row = pd.DataFrame([{
            "age": age, "resting_bp": resting_bp, "cholesterol": cholesterol, "max_hr": max_hr,
            "st_depression": st_depression, "num_major_vessels": float(num_major_vessels),
            "sex": sex, "chest_pain": chest_pain, "fasting_bs": fasting_bs, "rest_ecg": rest_ecg,
            "exercise_angina": exercise_angina, "slope": slope, "thalassemia": thalassemia}])[FEATURES]
        for col in CAT_COLS:
            row[col] = row[col].astype(object)
        p = float(model.predict_proba(row)[0, 1])
        kategori = "Rendah" if p < 0.4 else ("Sedang" if p < 0.6 else "Tinggi")

        k1, k2 = st.columns(2)
        with k1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%"},
                title={"text": "Probabilitas penyakit jantung"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": PINK},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": thr * 100},
                       "steps": [{"range": [0, 40], "color": "#e0f4f1"},
                                 {"range": [40, 60], "color": "#fff0f5"},
                                 {"range": [60, 100], "color": "#f8bbd0"}]}))
            fig.update_layout(height=320, margin=dict(t=60, b=10))
            st.plotly_chart(fig, width="stretch")
        with k2:
            st.subheader(f"Kategori risiko: {kategori}")
            if p >= thr:
                st.error(f"Prediksi: **PENYAKIT JANTUNG** (probabilitas {p:.1%} ≥ ambang {thr:.0%}).")
            else:
                st.success(f"Prediksi: **TIDAK SAKIT** (probabilitas {p:.1%} < ambang {thr:.0%}).")
            near = thr_df.iloc[(thr_df["threshold"] - thr).abs().argmin()]
            st.caption(f"Pada ambang ≈{near['threshold']:.1f}, model ini punya sensitivitas "
                       f"{near['test_sensitivity']:.0%} dan spesifisitas {near['test_specificity']:.0%} "
                       "pada data uji.")
            st.warning("Hasil ini bukan diagnosis medis. Konsultasikan dengan dokter.")


# ------------------------------------------------------------------ EKSPLORASI
elif page == "Eksplorasi Data":
    st.title("Eksplorasi Data")
    f1, f2 = st.columns(2)
    sex_f = f1.multiselect("Jenis kelamin", list(CODES["sex"].values()), default=list(CODES["sex"].values()))
    umur = f2.slider("Rentang usia", int(df.age.min()), int(df.age.max()),
                     (int(df.age.min()), int(df.age.max())))
    d = df[df["sex"].isin(sex_f) & df["age"].between(*umur)]

    if d.empty:
        st.info("Tidak ada data pada filter ini.")
    else:
        st.caption(f"{len(d)} pasien terpilih | proporsi penyakit jantung {d[TARGET].mean():.1%}")
        t1, t2, t3, t4 = st.tabs(["Fitur numerik", "Fitur kategorik", "Korelasi", "Hubungan 2 fitur"])
        with t1:
            fx = st.selectbox("Pilih fitur numerik", NUM_COLS, format_func=lambda v: LABELS[v])
            g1, g2 = st.columns(2)
            g1.plotly_chart(px.histogram(d, x=fx, color="status", barmode="overlay", opacity=0.7,
                                         color_discrete_map=COLOR, title="Histogram"), width="stretch")
            g2.plotly_chart(px.box(d, x="status", y=fx, color="status", color_discrete_map=COLOR,
                                   title="Boxplot"), width="stretch")
        with t2:
            fc = st.selectbox("Pilih fitur kategorik", CAT_COLS, format_func=lambda v: LABELS[v])
            r = d.groupby(fc)[TARGET].agg(["mean", "size"]).reset_index()
            r["persen"] = r["mean"] * 100
            r["kategori"] = r[fc].astype(str) + " (n=" + r["size"].astype(str) + ")"
            st.plotly_chart(px.bar(r, x="persen", y="kategori", orientation="h", range_x=[0, 100],
                                   labels={"persen": "Pasien dengan penyakit jantung (%)", "kategori": ""},
                                   color_discrete_sequence=[PINK]), width="stretch")
        with t3:
            corr = d[NUM_COLS + [TARGET]].corr(method="spearman").round(2)
            names = [LABELS.get(c, "Heart disease") for c in corr.columns]
            fig = px.imshow(corr.values, x=names, y=names, text_auto=True, zmin=-1, zmax=1,
                            color_continuous_scale="RdBu_r", aspect="auto", height=600)
            st.plotly_chart(fig, width="stretch")
            st.caption("Korelasi Spearman.")
        with t4:
            s1, s2 = st.columns(2)
            xa = s1.selectbox("Sumbu X", NUM_COLS, index=3, format_func=lambda v: LABELS[v])
            ya = s2.selectbox("Sumbu Y", NUM_COLS, index=4, format_func=lambda v: LABELS[v])
            st.plotly_chart(px.scatter(d, x=xa, y=ya, color="status", color_discrete_map=COLOR,
                                       opacity=0.8), width="stretch")
        with st.expander("Lihat tabel data"):
            st.dataframe(d.drop(columns="status"), width="stretch")


# ------------------------------------------------------------------ PERFORMA
elif page == "Performa Model":
    st.title("Performa Model")
    st.caption(f"Data latih {meta['n_train']} pasien, data uji {meta['n_test']} pasien. "
               f"Model terpilih (CV AUC tertinggi): **{best_name}**.")
    tabs = ["Data uji", "Cross-validation"] + (["Nested CV"] if nested_df is not None else []) + ["ROC dan confusion matrix"]
    tt = st.tabs(tabs)

    with tt[0]:
        show = test_df.copy()
        show["AUC (95% CI)"] = show.apply(lambda r: f"{r.roc_auc:.3f} [{r.auc_lo:.3f}-{r.auc_hi:.3f}]", axis=1)
        cols = ["accuracy", "precision", "recall", "specificity", "f1", "AUC (95% CI)", "brier"]
        st.dataframe(show[cols].round(3), width="stretch")
        long = test_df.reset_index().melt(id_vars="model",
                                          value_vars=["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"],
                                          var_name="metrik", value_name="nilai")
        st.plotly_chart(px.bar(long, x="model", y="nilai", color="metrik", barmode="group",
                               range_y=[0.5, 1.0], title="Metrik pada data uji"), width="stretch")
        st.caption(f"Data uji hanya {meta['n_test']} pasien, sehingga satu pasien dapat mengubah metrik "
                   "cukup besar. Perhatikan selang kepercayaan AUC.")

    with tt[1]:
        st.dataframe(cv_df.round(4), width="stretch")
        st.caption("Stratified 5-fold pada data latih. Model dipilih berdasarkan roc_auc.")

    idx = 2
    if nested_df is not None:
        with tt[2]:
            m = ["accuracy", "precision", "recall", "f1", "roc_auc"]
            st.dataframe(nested_df[[c for c in m if c in nested_df.columns]].round(4), width="stretch")
            st.caption("Nested cross-validation (outer 5-fold × 3 ulangan, seluruh data): estimasi paling jujur "
                       "karena tuning hiperparameter tidak bocor ke evaluasi.")
        idx = 3

    with tt[idx]:
        Xt = df.loc[meta["test_index"], FEATURES]
        yt = df.loc[meta["test_index"], TARGET]
        pr = model.predict_proba(Xt)[:, 1]
        fpr, tpr, _ = roc_curve(yt, pr)
        c1, c2 = st.columns(2)
        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{best_name} (AUC={roc_auc_score(yt, pr):.3f})")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False)
        fig.update_layout(title="Kurva ROC (data uji)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate", height=420)
        c1.plotly_chart(fig, width="stretch")
        r = test_df.loc[best_name]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        fig2 = px.imshow(cm, text_auto=True, x=["Pred: No", "Pred: Yes"], y=["Actual: No", "Actual: Yes"],
                         color_continuous_scale="RdPu", title="Confusion matrix (ambang 0,5)", height=420)
        fig2.update_coloraxes(showscale=False)
        c2.plotly_chart(fig2, width="stretch")


# ------------------------------------------------------------------ INTERPRETASI
elif page == "Interpretasi Model":
    st.title("Interpretasi Model")
    g1, g2 = st.columns(2)
    with g1:
        perm = pd.Series(meta["perm"]).rename(index=LABELS).sort_values()
        st.plotly_chart(px.bar(perm, orientation="h", title="Permutation importance (penurunan AUC data uji)",
                               labels={"value": "Penurunan ROC-AUC", "index": ""},
                               color_discrete_sequence=["#f06292"]).update_layout(showlegend=False),
                        width="stretch")
    with g2:
        mi = pd.Series(meta["mi"]).sort_values()
        mdf = pd.DataFrame({"variabel": [LABELS[c] for c in mi.index], "MI": mi.values,
                            "status": ["Terpilih" if c in meta["selected"] else "Tidak dipakai" for c in mi.index]})
        fig = px.bar(mdf, x="MI", y="variabel", color="status", orientation="h",
                     title=f"Mutual information (terpilih: top-{meta['k_star']} variabel)",
                     color_discrete_map={"Terpilih": PINK, "Tidak dipakai": "#d9c2cb"},
                     labels={"MI": "Mutual information", "variabel": ""})
        st.plotly_chart(fig, width="stretch")
        st.caption("Variabel berwarna pink dipakai oleh keempat model.")

    kc = pd.DataFrame(meta["k_curve"])
    lk = kc.melt(id_vars="k", var_name="model", value_name="CV AUC")
    st.subheader("Pemilihan jumlah variabel")
    fig3 = px.line(lk, x="k", y="CV AUC", color="model", markers=True)
    fig3.add_vline(x=meta["k_star"], line_dash="dash", line_color="gray")
    st.plotly_chart(fig3, width="stretch")
    st.caption("CV AUC pada data latih menurut jumlah variabel teratas MI. Garis putus-putus = jumlah yang dipakai.")

    st.subheader("Uji hubungan fitur dengan target (p-value)")
    pv = pd.Series(meta["pvalues"]).rename(index=LABELS).sort_values().to_frame("p-value")
    pv["signifikan (α=0,05)"] = pv["p-value"] < 0.05
    st.caption("Mann-Whitney U untuk fitur numerik, chi-square untuk fitur kategorik.")
    st.dataframe(pv.style.format({"p-value": "{:.2e}"}), width="stretch")


# ------------------------------------------------------------------ AMBANG
else:
    st.title("Analisis Ambang Keputusan")
    st.write("Pada kasus medis, pasien sakit yang terlewat (false negative) lebih berbahaya daripada alarm palsu. "
             "Menurunkan ambang menaikkan sensitivitas, dengan harga spesifisitas yang turun.")
    long = thr_df.melt(id_vars="threshold",
                       value_vars=["test_sensitivity", "test_specificity", "oof_sensitivity", "oof_specificity"],
                       var_name="ukuran", value_name="nilai")
    st.plotly_chart(px.line(long, x="threshold", y="nilai", color="ukuran", markers=True,
                            range_y=[0, 1], title="Sensitivitas dan spesifisitas menurut ambang"),
                    width="stretch")
    st.dataframe(thr_df.round(3), width="stretch", hide_index=True)
    st.caption("oof = prediksi out-of-fold pada data latih (lebih stabil); test = data uji.")
