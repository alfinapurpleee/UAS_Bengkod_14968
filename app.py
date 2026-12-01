import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="💼", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model_pindah_kerja.pkl")

model = load_model()

st.title("💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.write("Aplikasi berbasis Machine Learning (Random Forest) untuk memprediksi potensi peserta pelatihan mencari pekerjaan baru.")

with st.form("form_prediksi"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        sudah_ajukan_resign = st.selectbox("Sudah Ajukan Resign?", ["Belum", "Sudah"])
        skor_kepuasan_kerja = st.slider("Skor Kepuasan Kerja (30-90)", 30.0, 90.0, 65.0)
        persentase_kenaikan_gaji = st.slider("Persentase Kenaikan Gaji (%)", 0.0, 25.0, 10.0)
        akses_lamaran_linkedin = st.selectbox("Akses Lamaran LinkedIn", ["Tidak Pernah", "Kadang", "Sering"])
        estimasi_gaji_bulanan_juta = st.number_input("Estimasi Gaji Bulanan (Juta Rp)", 0.0, 100.0, 18.0)
        indeks_pembangunan_kota = st.slider("Indeks Pembangunan Kota (0-1)", 0.40, 1.00, 0.85)
        jarak_rumah_ke_kantor_km = st.number_input("Jarak Rumah ke Kantor (km)", 1.0, 100.0, 20.0)
        lama_pengalaman_thn = st.number_input("Lama Pengalaman Kerja (Tahun)", 0, 25, 5)

    with col2:
        kode_kota = st.text_input("Kode Kota (misal: K104)", "K104").upper()
        jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        pengalaman_relevan = st.selectbox("Pengalaman Relevan", ["Ada", "Tidak ada"])
        status_kuliah = st.selectbox("Status Kuliah", ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"])
        pendidikan = st.selectbox("Jenjang Pendidikan", ["SD", "SMA", "S1", "S2", "S3"])
        jurusan = st.selectbox("Jurusan", ["STEM", "Bisnis", "Humaniora", "Seni", "Tanpa jurusan", "Lainnya"])
        jeda_pindah_kerja_thn = st.number_input("Jeda Pindah Kerja (Tahun)", 0, 10, 1)

    with col3:
        ukuran_perusahaan = st.selectbox("Ukuran Perusahaan", ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"])
        tipe_perusahaan = st.selectbox("Tipe Perusahaan", ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya"])
        jam_pelatihan = st.number_input("Total Jam Pelatihan", 1.0, 500.0, 50.0)
        sumber_info = st.selectbox("Sumber Info Pelatihan", ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan"])
        skor_tes_awal = st.slider("Skor Tes Awal (0-100)", 0.0, 100.0, 65.0)
        jumlah_modul_selesai = st.number_input("Jumlah Modul Selesai", 0, 50, 8)
        kegiatan_ekstrakurikuler = st.selectbox("Kegiatan Ekstrakurikuler", ["Tidak Ada", "Olahraga", "Relawan", "Seni"])
        sertifikasi_it = st.selectbox("Sertifikasi IT", ["Tidak Ada", "Data Science Bootcamp", "SQL Performance Speci", "ML Ops Foundations", "Lainnya"])

    submit = st.form_submit_button("Prediksi Sekarang")

if submit:
    input_data = pd.DataFrame([{
        'kode_kota': kode_kota,
        'indeks_pembangunan_kota': indeks_pembangunan_kota,
        'jenis_kelamin': jenis_kelamin,
        'pengalaman_relevan': pengalaman_relevan,
        'status_kuliah': status_kuliah,
        'pendidikan': pendidikan,
        'jurusan': jurusan,
        'lama_pengalaman_thn': lama_pengalaman_thn,
        'ukuran_perusahaan': ukuran_perusahaan,
        'tipe_perusahaan': tipe_perusahaan,
        'jeda_pindah_kerja_thn': jeda_pindah_kerja_thn,
        'jam_pelatihan': jam_pelatihan,
        'sumber_info': sumber_info,
        'skor_tes_awal': skor_tes_awal,
        'jumlah_modul_selesai': jumlah_modul_selesai,
        'sudah_ajukan_resign': sudah_ajukan_resign,
        'skor_kepuasan_kerja': skor_kepuasan_kerja,
        'persentase_kenaikan_gaji': persentase_kenaikan_gaji,
        'jarak_rumah_ke_kantor_km': jarak_rumah_ke_kantor_km,
        'kegiatan_ekstrakurikuler': kegiatan_ekstrakurikuler,
        'akses_lamaran_linkedin': akses_lamaran_linkedin,
        'estimasi_gaji_bulanan_juta': estimasi_gaji_bulanan_juta,
        'sertifikasi_it': sertifikasi_it
    }])

    prediksi = model.predict(input_data)[0]
    probabilitas = model.predict_proba(input_data)[0]

    st.subheader("Hasil Prediksi:")
    if prediksi == 1:
        st.error(f"⚠️ **Berpotensi INGIN PINDAH KERJA (1)** — Probabilitas: **{probabilitas[1]*100:.2f}%**")
    else:
        st.success(f"✅ **Cenderung TIDAK PINDAH KERJA (0)** — Probabilitas Bertahan: **{probabilitas[0]*100:.2f}%**")
