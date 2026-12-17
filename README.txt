DEPLOYMENT K-MEANS - KEPUASAN FASILITAS KAMPUS

ISI FOLDER
- app.py              : aplikasi Streamlit untuk input 14 atribut dan menentukan cluster.
- model_kmeans.pkl    : centroid akhir dan nama fitur yang disimpan dari Google Colab.
- requirements.txt   : daftar pustaka Python yang diperlukan.

CARA MENJALANKAN DI VISUAL STUDIO CODE
1. Ekstrak folder deployment-kmeans.
2. Buka folder deployment-kmeans melalui Visual Studio Code.
3. Buka terminal pada folder tersebut.
4. (Disarankan) Buat virtual environment:
   python -m venv .venv
5. Aktifkan virtual environment di Windows:
   .venv\Scripts\activate
6. Instal pustaka:
   pip install -r requirements.txt
7. Jalankan aplikasi:
   streamlit run app.py
8. Browser akan membuka aplikasi Streamlit. Jika tidak terbuka otomatis,
   buka alamat lokal yang ditampilkan di terminal.

CATATAN METODE
File model_kmeans.pkl berisi dictionary dengan dua bagian:
- centroid: DataFrame berisi dua centroid akhir.
- fitur: daftar 14 nama atribut dan urutannya.

Aplikasi tidak melatih ulang K-Means. Aplikasi menghitung jarak Euclidean
input terhadap kedua centroid, lalu memilih cluster dengan jarak terkecil.
Nilai input dibatasi pada skala 1 sampai 10.
