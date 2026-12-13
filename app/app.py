"""Antarmuka klasifikasi dan evaluasi BPNN untuk Project 3 Data Sains."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import sklearn
import streamlit as st

from src.config import LABEL_DISPLAY, LABELS, MODELS
from src.report import format_number, show_evaluation, show_methodology
from src.utils import predict_one

st.set_page_config(page_title="Klasifikasi Pertumbuhan Balita", layout="wide")


@st.cache_resource
def load_artifacts(model_path, scaler_path, info_path, revisions):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return model, scaler, info


artifact_paths = (
    MODELS / "model_final.joblib",
    MODELS / "scaler.joblib",
    MODELS / "model_info.json",
)
try:
    artifact_revisions = tuple(path.stat().st_mtime_ns for path in artifact_paths)
    artifacts = load_artifacts(*artifact_paths, artifact_revisions)
except FileNotFoundError:
    artifacts = None

st.title("Klasifikasi Pertumbuhan Balita")
st.caption("Panjang atau tinggi badan menurut umur (PB/U atau TB/U), menggunakan BPNN")

classification, methodology, evaluation = st.tabs(
    ["Klasifikasi", "Bab III · Metodologi", "Bab IV · Hasil & Evaluasi"]
)

with classification:
    if artifacts is None:
        st.error("Model belum tersedia. Jalankan notebook 01 sampai 03 untuk menyiapkan aplikasi.")
    else:
        model, scaler, info = artifacts
        if info.get("sklearn_version") != sklearn.__version__:
            st.warning(
                f"Model dilatih dengan scikit-learn {info.get('sklearn_version')}, "
                f"sedangkan versi yang aktif adalah {sklearn.__version__}."
            )

        form_col, result_col = st.columns([1, 1], gap="large")
        with form_col:
            with st.form("pengukuran"):
                st.subheader("Input pengukuran")
                age_col, sex_col = st.columns(2)
                age = age_col.number_input("Umur (bulan)", min_value=0, max_value=60, value=12)
                sex = sex_col.selectbox("Jenis kelamin", ["laki-laki", "perempuan"])
                height = st.number_input(
                    "Panjang/tinggi badan (cm)", min_value=40.0, max_value=128.0,
                    value=75.0, step=0.1, format="%.1f",
                )
                st.caption(
                    "Umur 0–24 bulan diukur telentang. Di atas 24 bulan diukur berdiri."
                )
                submitted = st.form_submit_button("Klasifikasikan", type="primary")

        with result_col:
            with st.container(border=True):
                st.subheader("Hasil klasifikasi")
                if submitted:
                    label, probabilities = predict_one(age, sex, height, model, scaler)
                    score = format_number(probabilities[label] * 100, 1)
                    st.success(f"**{LABEL_DISPLAY[label]}** · Skor model {score}%")
                    scores = pd.DataFrame({
                        "Kategori": [LABEL_DISPLAY[label] for label in LABELS],
                        "Skor (%)": [probabilities[label] * 100 for label in LABELS],
                    })
                    st.bar_chart(
                        scores, x="Kategori", y="Skor (%)", horizontal=True,
                        sort=False, color="#18786D", height=205,
                    )
                else:
                    st.write("Isi formulir untuk melihat kategori dan skor dari model.")

        st.subheader("Model yang digunakan")
        architecture, accuracy, macro_f1 = st.columns(3)
        architecture.metric(
            info["model_name"].replace("model", "Model "),
            info["arsitektur"].replace("-", " → "),
            border=True,
        )
        accuracy.metric(
            "Akurasi uji", f"{format_number(info['accuracy_test'] * 100, 2)}%", border=True
        )
        macro_f1.metric(
            "F1 macro uji", f"{format_number(info['macro_f1_test'] * 100, 2)}%", border=True
        )
    st.caption(
        "Prototipe akademik untuk klasifikasi pengukuran saat ini. "
        "Penilaian kesehatan anak mengikuti pemeriksaan dan standar antropometri oleh tenaga kesehatan."
    )

with methodology:
    show_methodology()

with evaluation:
    show_evaluation(artifacts)
