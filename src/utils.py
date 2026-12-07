"""Fungsi bantu yang dipakai notebook dan aplikasi, agar preprocessing identik."""
import numpy as np
import pandas as pd

from .config import COL_JK, COL_TB, COL_UMUR, PROC, SEX_MAP


def load_split(name):
    """Baca train / val / test dari data/processed (JK sudah 0/1, fitur belum distandardisasi)."""
    return pd.read_csv(PROC / f"{name}.csv")


def build_X(df, scaler):
    """Susun matriks fitur [umur_std, jenis_kelamin, tinggi_std] memakai scaler dari data latih."""
    num = scaler.transform(df[[COL_UMUR, COL_TB]].to_numpy(dtype=float))
    sex = df[COL_JK].to_numpy(dtype=float)
    return np.column_stack([num[:, 0], sex, num[:, 1]])


def predict_one(umur, jenis_kelamin, tinggi, model, scaler):
    """Prediksi satu balita. jenis_kelamin: 'laki-laki' atau 'perempuan'."""
    df = pd.DataFrame({COL_UMUR: [umur], COL_JK: [SEX_MAP[jenis_kelamin]], COL_TB: [tinggi]})
    proba = model.predict_proba(build_X(df, scaler))[0]
    classes = list(model.classes_)
    label = classes[int(np.argmax(proba))]
    return label, dict(zip(classes, map(float, proba)))


def n_parameters(model):
    """Jumlah bobot + bias yang dilatih."""
    return int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_))
