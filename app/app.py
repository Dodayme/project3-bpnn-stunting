"""Aplikasi klasifikasi status PB/U atau TB/U balita dengan BPNN (Streamlit).
Jalankan dari folder utama proyek:  streamlit run app/app.py
"""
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
from src.utils import predict_one

st.set_page_config(page_title="Klasifikasi Status PB/U–TB/U Balita", page_icon="📏")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "model_final.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    info = json.loads((MODELS / "model_info.json").read_text(encoding="utf-8"))
    return model, scaler, info


st.title("📏 Klasifikasi Status Panjang/Tinggi Badan Balita")
st.caption("Backpropagation Neural Network (BPNN) · Project 3 Data Sains")

try:
    model, scaler, info = load_artifacts()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan notebook 01 sampai 03 terlebih dahulu.")
    st.stop()

if info.get("sklearn_version") != sklearn.__version__:
    st.warning(
        f"Model dilatih dengan scikit-learn {info.get('sklearn_version')}, "
        f"sedangkan yang terpasang {sklearn.__version__}. Samakan versinya jika terjadi galat."
    )

st.subheader("Input pengukuran")
col1, col2 = st.columns(2)
umur = col1.number_input("Umur (bulan)", min_value=0, max_value=60, value=12, step=1)
jk = col2.selectbox("Jenis kelamin", ["laki-laki", "perempuan"])
tinggi = st.number_input("Panjang/tinggi badan (cm)", min_value=40.0, max_value=128.0, value=75.0, step=0.1)
st.caption("Umur 0–24 bulan: panjang badan (terlentang). Di atas 24 bulan: tinggi badan (berdiri).")

if st.button("Klasifikasikan", type="primary"):
    label, proba = predict_one(umur, jk, tinggi, model, scaler)
    st.subheader("Hasil")
    st.success(f"**{LABEL_DISPLAY[label]}**  (keyakinan {proba[label]*100:.1f}%)")
    chart = pd.DataFrame({"Peluang": [proba[l] for l in LABELS]}, index=[LABEL_DISPLAY[l] for l in LABELS])
    st.bar_chart(chart)

with st.expander("Informasi model"):
    st.write(f"**Model:** {info['model_name']} (arsitektur {info['arsitektur']}, {info['jumlah_parameter']} parameter)")
    st.write(
        "Aktivasi hidden layer ReLU, output softmax 4 kelas, optimizer Adam, "
        f"learning rate {info['learning_rate']}, batch size {info['batch_size']}, "
        f"epoch dijalankan {info['epoch_dijalankan']}."
    )
    st.write(f"Macro F1 validasi: {info['macro_f1_val']:.4f} · Akurasi uji: {info['accuracy_test']:.4f} · Macro F1 uji: {info['macro_f1_test']:.4f}")
    st.write("Data: Stunting Toddler (Balita) Detection 121K rows (Kaggle, Rendi Putra Pradana). Rujukan: WHO Child Growth Standards dan Permenkes RI No. 2 Tahun 2020.")

st.info(
    "Aplikasi ini adalah prototipe tugas kuliah untuk mengklasifikasikan indeks PB/U atau TB/U. "
    "Hasilnya bukan diagnosis dan tidak menggantikan penilaian tenaga kesehatan."
)
