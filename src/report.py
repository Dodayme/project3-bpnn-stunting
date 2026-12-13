"""Tampilan Metodologi dan Hasil & Evaluasi dari artefak eksperimen proyek."""

import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .config import (
    COL_Y, LABEL_DISPLAY, LABELS, MLP_PARAMS, MODEL_CONFIGS, PROC, RESULTS, SEED,
    TIE_TOLERANCE,
)
from .utils import build_X, load_split

CLASS_NAMES = [LABEL_DISPLAY[label] for label in LABELS]


def format_number(value, decimals=0):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def percent(value):
    return f"{format_number(value * 100, 2)}%"


def read_result(name, **options):
    path = RESULTS / f"{name}.csv"
    return pd.read_csv(path, **options) if path.is_file() else None


def show_methodology():
    st.header("Metodologi penelitian")
    st.write(
        "Data pengukuran dibersihkan, tiga konfigurasi BPNN dilatih, "
        "lalu model terpilih diuji dan digunakan oleh aplikasi."
    )
    data, architecture = st.columns([1.2, 1], gap="large")
    with data:
        st.subheader("Dataset dan fitur")
        st.markdown(
            "Sumber data adalah [Stunting Toddler (Balita) Detection dari Kaggle]"
            "(https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows). "
            "Acuan kategorinya adalah [Permenkes Nomor 2 Tahun 2020]"
            "(https://jdih.kemkes.go.id/documents/peraturan-menteri-kesehatan-nomor-2-tahun-2020) "
            "dan [WHO Child Growth Standards]"
            "(https://www.who.int/tools/child-growth-standards/standards/length-height-for-age)."
        )
        st.table(pd.DataFrame([
            ("Umur", "0–60 bulan", "Menentukan umur pembanding pengukuran"),
            ("Jenis kelamin", "Laki-laki atau perempuan", "Menentukan tabel pertumbuhan"),
            ("Panjang atau tinggi", "Sentimeter", "Ukuran yang dibandingkan dengan acuan"),
        ], columns=["Fitur", "Masukan", "Peran"]))
        st.caption("Target berupa kategori Sangat pendek, Pendek, Normal, atau Tinggi.")

    with architecture:
        st.subheader("Tiga konfigurasi BPNN")
        rows = []
        for name, hidden_layers in MODEL_CONFIGS.items():
            layers = (3, *hidden_layers, len(LABELS))
            parameters = sum((left + 1) * right for left, right in zip(layers, layers[1:]))
            rows.append((
                name.replace("model", "Model "),
                " → ".join(map(str, layers)),
                parameters,
            ))
        st.table(pd.DataFrame(rows, columns=["Model", "Arsitektur", "Bobot dan bias"]))
        st.write(
            "ReLU digunakan pada lapisan tersembunyi, softmax pada keluaran, "
            "dan Adam untuk memperbarui bobot dari gradien cross-entropy."
        )
        st.caption(
            f"Laju belajar awal {format_number(MLP_PARAMS['learning_rate_init'], 3)} · "
            f"batch {MLP_PARAMS['batch_size']} · maksimal {MLP_PARAMS['max_iter']} epoch"
        )

    st.subheader("Preprocessing dan pembagian data")
    st.markdown(
        "1. Periksa nilai kosong dan label, rapikan kategori, lalu sisakan satu baris untuk setiap duplikat identik.\n"
        "2. Kodekan laki-laki sebagai 0 dan perempuan sebagai 1. Bagi data secara terstratifikasi dengan proporsi 70/15/15.\n"
        "3. Fit StandardScaler untuk umur dan tinggi hanya pada data latih. Gunakan scaler yang sama saat validasi, "
        "uji, dan prediksi aplikasi."
    )
    split_columns = st.columns(3)
    for column, (split, label) in zip(split_columns, (
        ("train", "Latih · 70%"), ("val", "Validasi · 15%"), ("test", "Uji · 15%")
    )):
        if (PROC / f"{split}.csv").is_file():
            column.metric(label, format_number(len(load_split(split))), border=True)
        else:
            column.metric(label, "—", border=True)
    st.caption("Angka pada kartu menunjukkan jumlah baris dari berkas hasil pembagian.")
    st.markdown(
        f"Pembagian memakai seed **{SEED}**. Pemilihan model memakai **F1 macro validasi** "
        f"dengan toleransi **{format_number(TIE_TOLERANCE * 100, 2)} poin persentase** "
        "untuk mengutamakan model yang lebih sederhana ketika skornya berdekatan. "
        "Data uji digunakan untuk evaluasi akhir model terpilih."
    )


def show_evaluation(artifacts):
    st.header("Hasil dan evaluasi model")
    final_test, experiments, exploration = st.tabs(
        ["Uji model terpilih", "Validasi & pelatihan", "Eksplorasi data"]
    )

    with final_test:
        if artifacts is None or not (PROC / "test.csv").is_file():
            st.info("Evaluasi uji tersedia setelah model final dan data uji dihasilkan oleh notebook proyek.")
        else:
            show_final_test(*artifacts)

    with experiments:
        comparison = read_result("metrik_validasi", index_col=0)
        history = read_result("log_pelatihan", index_col="model")
        if comparison is not None:
            st.subheader("Perbandingan tiga model pada data validasi")
            results = comparison.rename(index=lambda name: name.replace("model", "Model "))
            st.bar_chart(
                results["macro_f1"] * 100,
                x_label="Konfigurasi", y_label="F1 macro validasi (%)",
                color="#18786D", height=210,
            )
            validation = results.rename(columns={
                "accuracy": "Akurasi", "precision_macro": "Precision macro",
                "recall_macro": "Recall macro", "macro_f1": "F1 macro",
                "roc_auc_ovr": "ROC-AUC macro OvR",
            })
            for column in validation.columns:
                formatter = percent if column != "ROC-AUC macro OvR" else (
                    lambda value: format_number(value, 4)
                )
                validation[column] = validation[column].map(formatter)
            st.dataframe(validation, width="stretch")
            st.caption("Ketiga konfigurasi dibandingkan pada data validasi dengan pembagian yang sama.")

        if history is not None:
            st.subheader("Catatan pelatihan")
            training = history.rename(index=lambda name: name.replace("model", "Model "))
            training["belum_konvergen"] = training["belum_konvergen"].map({
                True: "Ada", False: "Tidak ada",
            })
            training = training.rename(columns={
                "jumlah_parameter": "Parameter", "epoch_dijalankan": "Epoch",
                "loss_akhir": "Loss akhir", "waktu_detik": "Waktu (detik)",
                "belum_konvergen": "Peringatan konvergensi",
            })
            st.dataframe(training[[
                "Parameter", "Epoch", "Loss akhir", "Waktu (detik)", "Peringatan konvergensi",
            ]], width="stretch")
            if (RESULTS / "kurva_loss.png").is_file():
                st.image(str(RESULTS / "kurva_loss.png"), caption="Kurva loss pelatihan tiga model")
        if comparison is None and history is None:
            st.info("Jalankan notebook 02 dan 03 untuk mengisi hasil pelatihan dan validasi.")

    with exploration:
        distribution = read_result("distribusi_kelas")
        if distribution is None:
            st.info("Jalankan notebook 00 untuk menghasilkan distribusi kelas dan grafik eksplorasi.")
        else:
            show_exploration(distribution)


def show_final_test(model, scaler, info):
    test = load_split("test")
    features = build_X(test, scaler)
    actual = test[COL_Y]
    predicted = model.predict(features)
    report = classification_report(
        actual, predicted, labels=LABELS, output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=LABELS)
    correct = int(matrix.trace())
    size = len(test)
    scores = report["macro avg"]
    model_name = info["model_name"].replace("model", "Model ")

    st.subheader(f"{model_name} pada data uji")
    st.write(
        f"**{format_number(correct)} dari {format_number(size)}** baris diklasifikasikan dengan benar."
    )
    accuracy, precision, recall, macro_f1 = st.columns(4)
    accuracy.metric("Akurasi", percent(correct / size), border=True)
    precision.metric("Precision macro", percent(scores["precision"]), border=True)
    recall.metric("Recall macro", percent(scores["recall"]), border=True)
    macro_f1.metric("F1 macro", percent(scores["f1-score"]), border=True)

    if set(actual) == set(model.classes_):
        auc = roc_auc_score(
            actual, model.predict_proba(features), labels=model.classes_,
            average="macro", multi_class="ovr",
        )
        st.caption(f"ROC-AUC macro OvR **{format_number(auc, 4)}**")

    st.subheader("Kinerja per kelas")
    details = [
        (LABEL_DISPLAY[label], percent(report[label]["precision"]),
         percent(report[label]["recall"]), percent(report[label]["f1-score"]),
         int(report[label]["support"]))
        for label in LABELS
    ]
    st.dataframe(pd.DataFrame(details, columns=[
        "Kategori", "Precision", "Recall", "F1-score", "Jumlah aktual",
    ]), hide_index=True, width="stretch")

    errors = matrix.copy()
    for i in range(len(LABELS)):
        errors[i, i] = 0
    largest_error = int(errors.max())
    supported_labels = [label for label in LABELS if report[label]["support"] > 0]
    lowest = min(supported_labels, key=lambda label: report[label]["f1-score"])
    st.write(
        f"F1-score terendah adalah kelas **{LABEL_DISPLAY[lowest]}** "
        f"({percent(report[lowest]['f1-score'])})."
    )

    st.subheader("Confusion matrix uji")
    st.caption("Baris menunjukkan kelas aktual, kolom menunjukkan kelas hasil prediksi.")
    st.dataframe(
        pd.DataFrame(matrix, columns=CLASS_NAMES, index=CLASS_NAMES).rename_axis("Aktual"),
        width="stretch",
    )
    if largest_error:
        row, column = divmod(int(errors.argmax()), len(LABELS))
        st.write(
            f"Dari **{format_number(size - correct)}** kesalahan, yang paling sering adalah "
            f"**{CLASS_NAMES[row]} → {CLASS_NAMES[column]}** ({format_number(largest_error)} baris)."
        )


def show_exploration(distribution):
    raw = int(distribution["jumlah_awal"].sum())
    clean = int(distribution["jumlah_unik"].sum())
    before, after, removed = st.columns(3)
    before.metric("Baris awal", format_number(raw), border=True)
    after.metric("Baris unik", format_number(clean), border=True)
    removed.metric("Duplikat dikeluarkan", format_number(raw - clean), border=True)
    distribution = distribution.copy()
    distribution["Status Gizi"] = distribution["Status Gizi"].map(LABEL_DISPLAY)
    distribution = distribution.rename(columns={
        "Status Gizi": "Kategori", "jumlah_awal": "Data awal",
        "jumlah_unik": "Data unik", "persen_unik": "Proporsi data unik (%)",
    })

    st.subheader("Distribusi kategori")
    st.bar_chart(
        distribution, x="Kategori", y=["Data awal", "Data unik"],
        x_label="Kategori", y_label="Jumlah baris", stack=False,
        color=["#B7D9D4", "#18786D"], height=240,
    )
    st.dataframe(distribution, hide_index=True, width="stretch")
    st.caption("Setiap baris berisi kombinasi pengukuran. Kategori Normal paling banyak pada dataset ini.")
    figures = (
        ("eda_scatter_umur_tinggi.png", "Hubungan umur dan ukuran tubuh menurut kategori"),
        ("eda_boxplot_tinggi.png", "Sebaran ukuran tubuh menurut kelompok umur dan jenis kelamin"),
    )
    for filename, caption in figures:
        path = RESULTS / filename
        if path.is_file():
            with st.expander(caption):
                st.image(str(path), caption=caption)
