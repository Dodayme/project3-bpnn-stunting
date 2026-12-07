"""Konfigurasi bersama untuk semua notebook dan aplikasi. Ubah di sini saja."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

RAW_CSV = ROOT / "data" / "raw" / "data_balita.csv"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

COL_UMUR = "Umur (bulan)"
COL_JK = "Jenis Kelamin"
COL_TB = "Tinggi Badan (cm)"
COL_Y = "Status Gizi"

SEX_MAP = {"laki-laki": 0, "perempuan": 1}

# Urutan kelas dipakai di semua tabel, grafik, dan confusion matrix
LABELS = ["severely stunted", "stunted", "normal", "tinggi"]
LABEL_DISPLAY = {
    "severely stunted": "Sangat pendek",
    "stunted": "Pendek",
    "normal": "Normal menurut umur",
    "tinggi": "Tinggi menurut umur",
}

# Tiga konfigurasi BPNN (sesuai dokumen kelompok)
MODEL_CONFIGS = {
    "model1": (8,),
    "model2": (16, 8),
    "model3": (32, 16),
}

# Pengaturan pelatihan yang sama untuk ketiga model
MLP_PARAMS = dict(
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=100,          # jika masih ConvergenceWarning, boleh dinaikkan (mis. 300) untuk ketiga model
    batch_size=32,
    alpha=0.0001,
    shuffle=True,
    random_state=SEED,
    tol=0.0001,
    n_iter_no_change=10,
    early_stopping=False,
)

# Jika selisih macro F1 validasi dua model kurang dari ini, pilih model yang lebih sederhana
TIE_TOLERANCE = 0.001
