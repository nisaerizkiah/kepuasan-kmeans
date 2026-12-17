from pathlib import Path
# Membaca file model model_kmeans.pkl
import pickle
# Melakukan perhitungan angka dan jarak
import numpy as np
# Mengolah dan menampilkan data dalam bentuk tabel
import pandas as pd
# Membuat tampilan aplikasi web
import streamlit as st


# 1. Konfigurasi halaman

st.set_page_config(
    page_title="Clustering Kepuasan Fasilitas Kampus",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_kmeans.pkl"


# 2. Memuat model hasil proses K-Means dari Google Colab
#    File Pickle berisi centroid akhir dan nama fitur.

@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        saved_model = pickle.load(file)

    if not isinstance(saved_model, dict):
        raise ValueError("Format file model tidak sesuai.")
    if "centroid" not in saved_model or "fitur" not in saved_model:
        raise ValueError("File model harus memiliki 'centroid' dan 'fitur'.")

    centroids_df = saved_model["centroid"]
    features = saved_model["fitur"]

    # Menyamakan urutan kolom centroid dengan daftar fitur tersimpan.
    centroids = centroids_df[features].to_numpy(dtype=float)
    return centroids, features


try:
    centroids, features = load_model()
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.info("Pastikan model_kmeans.pkl berada satu folder dengan app.py.")
    st.stop()


# 3. Judul dan petunjuk aplikasi

st.title(" Pengelompokan Kepuasan Fasilitas Kampus")
st.write(
    "Aplikasi ini mengelompokkan data penilaian fasilitas kampus "
    "menggunakan algoritma K-Means dengan dua centroid hasil penelitian."
)
st.caption(
    "Masukkan penilaian setiap fasilitas menggunakan skala 1–10. "
    "Nilai 1 menunjukkan penilaian terendah dan 10 tertinggi."
)


# 4. Form input 14 atribut

with st.form("form_penilaian_fasilitas"):
    st.subheader("Input Penilaian Fasilitas")
    st.write("Isi seluruh nilai fasilitas sesuai penilaian yang ingin diuji.")

    values = []
    columns = st.columns(2)
    for index, feature in enumerate(features):
        with columns[index % 2]:
            value = st.number_input(
                label=feature,
                min_value=1.0,
                max_value=10.0,
                value=5.0,
                step=1.0,
                key=f"feature_{index}",
            )
            values.append(value)

    submitted = st.form_submit_button("Proses Clustering", type="primary")


# 5. Menghitung jarak Euclidean dan menentukan cluster

if submitted:
    input_data = np.array(values, dtype=float)

    # Jarak Euclidean antara data input dengan masing-masing centroid.
    distances = np.linalg.norm(centroids - input_data, axis=1)

    # Indeks centroid dengan jarak terkecil; nomor cluster dimulai dari 1.
    nearest_index = int(np.argmin(distances))
    predicted_cluster = nearest_index + 1

    st.divider()
    st.subheader("Hasil Clustering")
    st.success(f"Data penilaian termasuk **Cluster {predicted_cluster}**")

    result_df = pd.DataFrame(
        {
            "Cluster": [f"Cluster {i + 1}" for i in range(len(distances))],
            "Jarak Euclidean": distances,
        }
    )
    st.write("Perbandingan jarak terhadap centroid:")
    st.dataframe(
        result_df.style.format({"Jarak Euclidean": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Cluster dipilih berdasarkan jarak Euclidean terkecil antara data "
        "input dan centroid akhir yang tersimpan."
    )

    with st.expander("Lihat kembali nilai input"):
        input_df = pd.DataFrame([input_data], columns=features)
        st.dataframe(input_df, use_container_width=True, hide_index=True)


# 6. Informasi model

with st.expander("Informasi model yang digunakan"):
    st.write(f"Jumlah cluster: {len(centroids)}")
    st.write(f"Jumlah atribut: {len(features)}")
    st.write("Metode penentuan cluster: jarak Euclidean ke centroid terdekat.")
    st.write(
        "Model menggunakan 2 centroid akhir hasil proses clustering "
        "untuk menentukan kelompok berdasarkan data penilaian yang dimasukkan dan "
        "untuk menghitung jarak Euclidean dari input pengguna dan menentukan cluster berdasarkan jarak terdekat"
    )
