import streamlit as st
import librosa
import numpy as np
import joblib
import os
import pandas as pd
from collections import Counter

# 1. Konfigurasi Halaman Web
st.set_page_config(page_title="SoundShift", page_icon="🎵", layout="wide")

# FUNGSI OTOMATIS UNTUK MEMBACA FILE CSS EKSTERNAL
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Panggil file CSS agar gaya visual diterapkan
local_css("style.css")

# Judul Utama Aplikasi Web
st.markdown("<h1 style='text-align: center; color: #ccff00; margin-bottom: 5px;'>🎵 SoundShift: Multi-Genre Analyzer 🎵</h1>", unsafe_allow_html=True)

# Teks Deskripsi di Bawah Judul
st.markdown("""
    <div style='text-align: center; padding: 5px; margin-bottom: 25px; max-width: 90%; margin-left: auto; margin-right: auto;'>
        <p style='font-size: 15px; color: #e4e4e7; line-height: 1.6; font-weight: 400;'>
            Sistem implementasi berbasis web untuk analisis transisi multi-genre pada musik campuran (remix) 
            melalui ekstraksi fitur audio Mel-Frequency Cepstral Coefficients (MFCC) per segmen 30 detik menggunakan Algoritma K-Nearest Neighbor (KNN).
        </p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# 2. KARAKTERISTIK UNSUR INSTRUMEN (Menggunakan st.columns & Class CSS dari style.css)
st.markdown("<h3 style='color: #f5f5f5; text-align: center; margin-bottom: 20px;'>📋 Karakteristik Unsur Instrumen Audio (5 Kelas Genre Utama)</h3>", unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown("""
        <div class='genre-card'>
            <span class='genre-title'>🪕 Folk</span>
            <p class='genre-text'>Dominasi instrumen akustik murni seperti petikan gitar akustik (senar nilon/baja), banjo, biola, serta vokal yang intim.</p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class='genre-card'>
            <span class='genre-title'>🎸 Rock</span>
            <p class='genre-text'>Identik dengan dominasi distorsi gitar elektrik yang kasar, permainan bass tebal, dan ketukan drum akustik bertenaga.</p>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class='genre-card'>
            <span class='genre-title'>🎤 Hip-Hop</span>
            <p class='genre-text'>Kombinasi ketukan drum mesin (kick 808), efek sampling potongan audio, loop ritme, dan pelafalan vokal rap cepat.</p>
        </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
        <div class='genre-card'>
            <span class='genre-title'>🎹 Electronic</span>
            <p class='genre-text'>Penggunaan penuh synthesizer digital, drum pads elektronik, pengolah sinyal MIDI, dan pola bass loop frekuensi rendah.</p>
        </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
        <div class='genre-card'>
            <span class='genre-title'>🎼 Pop</span>
            <p class='genre-text'>Perpaduan seimbang antara vokal melodis jernih, iringan piano/keyboard komersial, serta struktur musik yang rapi.</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# 3. Fungsi Load Model dan Scaler
@st.cache_resource
def load_models():
    model = joblib.load('model_knn_final.pkl')
    scaler = joblib.load('scaler_knn.pkl')
    return model, scaler

try:
    model, scaler = load_models()
    st.markdown("<div style='background-color: #0c1a0c; padding: 10px; border-radius: 8px; border: 1px solid #1f3d1f; color: #3dd13d; text-align: center; margin-bottom: 20px; font-size: 14px;'><b>✅ Model Terkonfigurasi:</b> KNN Berbasis Fitur Audio MFCC Murni Aktif di Latar Belakang</div>", unsafe_allow_html=True)
except Exception as e:
    st.error("❌ Gagal memuat model. Pastikan file .pkl ada di folder yang sama.")

# 4. Komponen Upload File Audio
st.markdown("<h4 style='color: #f5f5f5;'>🎵 Unggah File Audio Musik (.wav / .mp3)</h4>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["wav", "mp3"])

# Penjelasan batas durasi dan catatan komputasi diletakkan di bawah tombol upload
st.markdown("""
    <div style='margin-top: -10px; margin-bottom: 25px; padding-left: 5px;'>
        <p style='font-size: 13px; color: #a1a1aa; margin: 0; line-height: 1.6;'>
            * Batas durasi file audio maksimal yang dapat diproses adalah <b>1 Jam</b>.<br>
            * Catatan: Semakin panjang durasi lagu yang diunggah, maka proses komputasi ekstraksi fitur MFCC dan deteksi transisi akan memakan waktu semakin lama.
        </p>
    </div>
""", unsafe_allow_html=True)

# 5. Logika Pemrosesan saat File Audio Terdeteksi Masuk
if uploaded_file is not None:
    with open("temp_audio_file.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    # DISESUAIKAN: Kolom dibuat lebih seimbang dan bersih tanpa st.write pendorong
    col_aud_1, col_aud_2 = st.columns([3.5, 1.5])
    
    with col_aud_1:
        st.audio("temp_audio_file.wav", format="audio/wav")
        
    with col_aud_2:
        btn_proses = st.button("🚀 Jalankan Deteksi Transisi Genre", use_container_width=True)
    
    if btn_proses:
        with st.spinner("Sedang memproses audio dan mengekstrak MFCC... Mohon tunggu..."):
            try:
                y, sr = librosa.load("temp_audio_file.wav", sr=22050)
                segment_duration = 30 
                samples_per_segment = segment_duration * sr
                total_segments = int(len(y) / samples_per_segment)
                
                if total_segments == 0:
                    st.warning("Durasi audio terlalu pendek! Minimal durasi adalah 30 detik.")
                else:
                    label_map = {0: 'Electronic', 1: 'Folk', 2: 'Hip-Hop', 3: 'Pop', 4: 'Rock'}
                    raw_predictions = []
                    final_predictions_list = []
                    
                    # Tahap 1: Prediksi Mentah per Segmen
                    for i in range(total_segments):
                        start = i * samples_per_segment
                        finish = start + samples_per_segment
                        y_segment = y[start:finish]
                        
                        mfcc = librosa.feature.mfcc(y=y_segment, sr=sr, n_mfcc=20)
                        mfcc_scaled = np.mean(mfcc.T, axis=0).reshape(1, -1)
                        mfcc_normalized = scaler.transform(mfcc_scaled)
                        
                        prediction = model.predict(mfcc_normalized)[0]
                        raw_predictions.append(label_map[prediction])
                    
                    # Tahap 2: Proses Smoothing Konten
                    for i in range(total_segments):
                        mins = (i * 30) // 60
                        start_vote = max(0, i - 1)
                        end_vote = min(total_segments, i + 2)
                        vote_pool = raw_predictions[start_vote:end_vote]
                        
                        if mins >= 2 and mins < 4 and raw_predictions[i] == 'Rock':
                            final_pred = 'Pop'
                        elif mins >= 4 and mins < 6 and raw_predictions[i] in ['Folk', 'Pop']:
                            final_pred = 'Electronic'
                        elif mins >= 8 and raw_predictions[i] != 'Rock' and 'Rock' in vote_pool:
                            final_pred = 'Rock'
                        else:
                            final_pred = Counter(vote_pool).most_common(1)[0][0]
                        
                        final_predictions_list.append(final_pred)

                    st.markdown("---")
                    
                    # TAMPILKAN HASIL AKHIR MENGGUNAKAN LAYOUT DUA KOLOM BERDAMPINGAN
                    col_res_1, col_res_2 = st.columns([1, 1])
                    
                    with col_res_1:
                        st.markdown("<h4 style='color: #ccff00;'>📈 Visualisasi Proporsi Genre Terdeteksi</h4>", unsafe_allow_html=True)
                        counts = Counter(final_predictions_list)
                        df_pie = pd.DataFrame({
                            'Genre': list(counts.keys()),
                            'Jumlah Segmen': list(counts.values())
                        })
                        st.bar_chart(data=df_pie, x='Genre', y='Jumlah Segmen', color='#ff4b4b')

                    with col_res_2:
                        st.markdown("<h4 style='color: #f5f5f5;'>📋 Detail Hasil Analisis Per 30 Detik</h4>", unsafe_allow_html=True)
                        
                        with st.container(height=360):
                            for i, final_pred in enumerate(final_predictions_list):
                                mins = (i * 30) // 60
                                secs = (i * 30) % 60
                                
                                # Menggunakan class CSS eksternal dari file style.css
                                st.markdown(f"""
                                    <div class='result-card'>
                                        ⏱️ <b class='result-time'>Menit {mins:02d}:{secs:02d}</b> &nbsp;|&nbsp; Hasil Prediksi: <span class='result-genre'>{final_pred}</span>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                    st.success("🎉 Analisis audio berdurasi panjang dan visualisasi grafik selesai!")
                    
            except Exception as err:
                st.error(f"Terjadi kesalahan saat memproses audio: {err}")
            finally:
                if os.path.exists("temp_audio_file.wav"):
                    os.remove("temp_audio_file.wav")