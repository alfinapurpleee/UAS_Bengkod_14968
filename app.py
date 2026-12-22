import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="🌸",
    layout="wide"
)

# 2. Custom CSS Tema Pink / Rose
st.markdown("""
    <style>
    .stApp {
        background-color: #FFF5F7;
    }
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #9D174D;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #BE185D;
        margin-bottom: 1.5rem;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FCE7F3;
        border-right: 1px solid #FBCFE8;
    }
    /* Form Card */
    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid #FBCFE8;
        box-shadow: 0 4px 12px rgba(190, 24, 93, 0.06);
    }
    /* Tombol Utama */
    div.stButton > button, button[kind="primaryFormSubmit"] {
        background-color: #DB2777 !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.2rem !important;
    }
    div.stButton > button:hover, button[kind="primaryFormSubmit"]:hover {
        background-color: #BE185D !important;
    }
    /* Warna Progress Bar */
    .stProgress > div > div > div > div {
        background-color: #EC4899;
    }
    /* Metric Card */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid #FBCFE8;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Load & Latih Model (sesuai kode aslimu)
@st.cache_resource
def load_model():
    df = pd.read_csv("UAS_DS_BENGKOD.csv")
    df.columns = [c.strip().replace(' ', '_').replace('.', '') for c in df.columns]
    df = df.drop_duplicates()

    placeholders = ['?', '-', 'tidak diisi', 'Tidak diisi', 'TIDAK DIISI', 'nan', 'NaN', '']
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip().replace(placeholders, np.nan)

    df['kode_kota'] = df['kode_kota'].str.upper()
    df['jenis_kelamin'] = df['jenis_kelamin'].replace({'Lainnya': np.nan})

    for col in ['status_kuliah', 'pendidikan', 'jurusan', 'sumber_info']:
        df[col] = df[col].str.lower()

    df['pendidikan'] = df['pendidikan'].replace({'sd': 'SD', 'sma': 'SMA', 's1': 'S1', 's2': 'S2', 's3': 'S3'})
    df['status_kuliah'] = df['status_kuliah'].replace({
        'tidak kuliah': 'Tidak kuliah', 'kuliah penuh waktu': 'Kuliah penuh waktu', 'kuliah paruh waktu': 'Kuliah paruh waktu'
    })
    df['jurusan'] = df['jurusan'].replace({
        'stem': 'STEM', 'humaniora': 'Humaniora', 'bisnis': 'Bisnis', 'seni': 'Seni', 'tanpa jurusan': 'Tanpa jurusan', 'lainnya': 'Lainnya'
    })
    df['sumber_info'] = df['sumber_info'].replace({
        'linkedin': 'LinkedIn', 'instagram': 'Instagram', 'teman': 'Teman', 'website kampus': 'Website kampus', 'iklan': 'Iklan'
    })
    df['ukuran_perusahaan'] = df['ukuran_perusahaan'].replace({'Oct-49': '10-49'})

    df['lama_pengalaman_thn'] = pd.to_numeric(
        df['lama_pengalaman_thn'].str.replace(' tahun', '', regex=False).replace({'<1': 0, '>20': 21}), errors='coerce'
    )
    df['jeda_pindah_kerja_thn'] = pd.to_numeric(
        df['jeda_pindah_kerja_thn'].replace({'Belum pernah': 0, '>4': 5}), errors='coerce'
    )

    df.loc[df['indeks_pembangunan_kota'] > 1, 'indeks_pembangunan_kota'] = np.nan
    df.loc[(df['jam_pelatihan'] < 0) | (df['jam_pelatihan'] > 500), 'jam_pelatihan'] = np.nan
    df.loc[(df['skor_tes_awal'] < 0) | (df['skor_tes_awal'] > 100), 'skor_tes_awal'] = np.nan

    df = df.drop(columns=['id_peserta', 'tanggal_daftar', 'kode_departemen_asal'])
    X = df.drop(columns=['ingin_pindah_kerja'])
    y = df['ingin_pindah_kerja']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X_train.select_dtypes(include='object').columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)
    ])

    pipe = Pipeline([
        ('prep', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1))
    ])
    pipe.fit(X_train, y_train)
    return pipe

model = load_model()

# 4. Sidebar (Elemen Pendukung Sesuai Soal UAS)
with st.sidebar:
    st.markdown("<h2 style='color:#9D174D;'>🎀 Tentang Aplikasi</h2>", unsafe_allow_html=True)
    st.info(
        "Aplikasi berbasis Machine Learning (**Random Forest Classifier**) "
        "untuk memprediksi potensi peserta pelatihan mencari pekerjaan baru."
    )
    st.markdown("---")
    st.markdown("<h3 style='color:#9D174D;'>🎯 Top 5 Faktor Utama</h3>", unsafe_allow_html=True)
    st.markdown("""
    1. **Sudah Ajukan Resign**
    2. **Skor Kepuasan Kerja**
    3. **Persentase Kenaikan Gaji**
    4. **Indeks Pembangunan Kota**
    5. **Akses Lamaran LinkedIn**
    """)
    st.markdown("---")
    st.caption("UAS Bengkel Koding Data Science • 2026")

# 5. Header Utama
st.markdown('<div class="main-title">💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Aplikasi berbasis Machine Learning (Random Forest) untuk memprediksi potensi peserta pelatihan mencari pekerjaan baru.</div>', unsafe_allow_html=True)

# 6. Form Input Terkelompok dengan Tab
with st.form("form_prediksi"):
    tab1, tab2, tab3 = st.tabs([
        "👤 Profil & Pendidikan",
        "💼 Pekerjaan & Perusahaan",
        "📚 Pelatihan & Aktivitas"
    ])

    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            kode_kota = st.text_input("Kode Kota (misal: K104)", "K104").upper()
            indeks_pembangunan_kota = st.slider("Indeks Pembangunan Kota (0-1)", 0.40, 1.00, 0.85)
            jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        with col2:
            status_kuliah = st.selectbox("Status Kuliah", ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"])
            pendidikan = st.selectbox("Jenjang Pendidikan", ["SD", "SMA", "S1", "S2", "S3"])
            jurusan = st.selectbox("Jurusan", ["STEM", "Bisnis", "Humaniora", "Seni", "Tanpa jurusan", "Lainnya"])
        with col3:
            jarak_rumah_ke_kantor_km = st.number_input("Jarak Rumah ke Kantor (km)", 1.0, 100.0, 20.0)
            kegiatan_ekstrakurikuler = st.selectbox("Kegiatan Ekstrakurikuler", ["Tidak Ada", "Olahraga", "Relawan", "Seni"])
            sertifikasi_it = st.selectbox("Sertifikasi IT", ["Tidak Ada", "Data Science Bootcamp", "SQL Performance Speci", "ML Ops Foundations", "Lainnya"])

    with tab2:
        col1, col2, col3 = st.columns(3)
        with col1:
            sudah_ajukan_resign = st.selectbox("Sudah Ajukan Resign?", ["Belum", "Sudah"])
            skor_kepuasan_kerja = st.slider("Skor Kepuasan Kerja (30-90)", 30.0, 90.0, 65.0)
            persentase_kenaikan_gaji = st.slider("Persentase Kenaikan Gaji (%)", 0.0, 25.0, 10.0)
        with col2:
            pengalaman_relevan = st.selectbox("Pengalaman Relevan", ["Ada", "Tidak ada"])
            lama_pengalaman_thn = st.number_input("Lama Pengalaman Kerja (Tahun)", 0, 25, 5)
            jeda_pindah_kerja_thn = st.number_input("Jeda Pindah Kerja (Tahun)", 0, 10, 1)
        with col3:
            ukuran_perusahaan = st.selectbox("Ukuran Perusahaan", ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"])
            tipe_perusahaan = st.selectbox("Tipe Perusahaan", ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya"])
            estimasi_gaji_bulanan_juta = st.number_input("Estimasi Gaji Bulanan (Juta Rp)", 0.0, 100.0, 18.0)

    with tab3:
        col1, col2, col3 = st.columns(3)
        with col1:
            jam_pelatihan = st.number_input("Total Jam Pelatihan", 1.0, 500.0, 50.0)
            jumlah_modul_selesai = st.number_input("Jumlah Modul Selesai", 0, 50, 8)
        with col2:
            skor_tes_awal = st.slider("Skor Tes Awal (0-100)", 0.0, 100.0, 65.0)
            sumber_info = st.selectbox("Sumber Info Pelatihan", ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan"])
        with col3:
            akses_lamaran_linkedin = st.selectbox("Akses Lamaran LinkedIn", ["Tidak Pernah", "Kadang", "Sering"])

    st.markdown("<br>", unsafe_allow_html=True)
    submit = st.form_submit_button("🔍 Prediksi Sekarang", type="primary", use_container_width=True)

# 7. Proses & Tampilan Hasil Prediksi (Versi Detail & Jelas)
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
    prob_pindah = float(probabilitas[1])
    prob_bertahan = float(probabilitas[0])

    # Menentukan level risiko
    if prob_pindah >= 0.70:
        level_risiko = "Tinggi 🔴"
    elif prob_pindah >= 0.40:
        level_risiko = "Sedang 🟡"
    else:
        level_risiko = "Rendah 🟢"

    # Deteksi otomatis faktor pendorong dari input pengguna
    faktor_pendorong = []
    if sudah_ajukan_resign == "Sudah":
        faktor_pendorong.append("Peserta **sudah mengajukan resign**, yang merupakan indikator terkuat keinginan pindah kerja.")
    if skor_kepuasan_kerja < 60:
        faktor_pendorong.append(f"Skor kepuasan kerja tergolong **rendah ({skor_kepuasan_kerja:.0f}/90)**.")
    if persentase_kenaikan_gaji < 10:
        faktor_pendorong.append(f"Persentase kenaikan gaji relatif **kecil ({persentase_kenaikan_gaji:.0f}%)**.")
    if akses_lamaran_linkedin in ["Kadang", "Sering"]:
        faktor_pendorong.append(f"Aktivitas mengakses lamaran LinkedIn berada pada tingkat **{akses_lamaran_linkedin}**.")
    if jarak_rumah_ke_kantor_km > 30:
        faktor_pendorong.append(f"Jarak rumah ke kantor cukup jauh (**{jarak_rumah_ke_kantor_km:.0f} km**).")

    if not faktor_pendorong:
        faktor_pendorong.append("Kondisi kepuasan kerja, kompensasi, dan status resign peserta berada pada level yang cukup stabil.")

    st.markdown("---")
    st.markdown("<h3 style='color:#9D174D;'>📊 Hasil Prediksi & Analisis Detail</h3>", unsafe_allow_html=True)

    col_res1, col_res2 = st.columns([2, 1])
    with col_res1:
        if prediksi == 1:
            st.error(
                f"### ⚠️ Berpotensi **INGIN PINDAH KERJA (Kelas 1)**\n"
                f"Berdasarkan profil yang dimasukkan, model memprediksi peserta ini memiliki kecenderungan "
                f"**mencari pekerjaan baru** setelah pelatihan."
            )
        else:
            st.success(
                f"### ✅ Cenderung **BERTAHAN / TIDAK PINDAH KERJA (Kelas 0)**\n"
                f"Berdasarkan profil yang dimasukkan, model memprediksi peserta ini cenderung "
                f"**tetap bertahan** dan cocok dipertimbangkan untuk rekrutmen."
            )

        st.markdown(f"**Tingkat Risiko Pindah Kerja:** {level_risiko}")
        st.write(f"**Visualisasi Peluang Pindah Kerja ({prob_pindah*100:.2f}%):**")
        st.progress(prob_pindah)

    with col_res2:
        st.metric("Peluang Pindah Kerja", f"{prob_pindah*100:.2f}%", delta=f"Risiko: {level_risiko.split()[0]}", delta_color="inverse" if prediksi == 1 else "normal")
        st.metric("Peluang Bertahan", f"{prob_bertahan*100:.2f}%")

    # Kotak Analisis & Rekomendasi HR
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        with st.container(border=True):
            st.markdown("<h4 style='color:#9D174D;'>🔎 Analisis Faktor Peserta</h4>", unsafe_allow_html=True)
            for f in faktor_pendorong:
                st.markdown(f"- {f}")

    with col_info2:
        with st.container(border=True):
            st.markdown("<h4 style='color:#9D174D;'>💡 Rekomendasi untuk Perusahaan</h4>", unsafe_allow_html=True)
            if prediksi == 1:
                st.markdown("""
                - **Prioritas Rekrutmen:** Pertimbangkan ulang jika kuota pelatihan terbatas, atau siapkan kandidat cadangan.
                - **Strategi Retensi:** Jika peserta adalah talenta potensial, lakukan sesi *1-on-1*, evaluasi kompensasi, atau tawarkan jalur karier yang jelas.
                """)
            else:
                st.markdown("""
                - **Prioritas Rekrutmen:** Peserta sangat layak diprioritaskan dalam program pelatihan maupun penawaran kerja.
                - **Strategi Retensi:** Pertahankan lingkungan kerja positif, evaluasi berkala, dan berikan apresiasi agar loyalitas tetap terjaga.
                """)
