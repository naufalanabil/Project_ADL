import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Dense
import numpy as np
from PIL import Image
import os

# --- JAMU KHUSUS: Mengatasi Unrecognized keyword arguments 'quantization_config' ---
class SafeDense(Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

# 1. Konfigurasi Halaman & Identitas (Naufal - 4IA14)
st.set_page_config(page_title="Fish Species Classification", layout="centered")

with st.sidebar:
    st.title("📌 Identitas Mahasiswa")
    st.info("""
    **Nama:** Naufal Ardra Anabil  
    **NPM:** 51422215  
    **Kelas:** 4IA14  
    **Matkul:** Algoritma Deep Learning
    """)
    
    st.markdown("---")
    st.subheader("⚙️ Model Configuration")
    
    option = st.selectbox(
        'Pilih Model:',
        ('Improved Model', 'Final Trained Model', 'Best Fish Model')
    )

    model_paths = {
        'Improved Model': 'improved_model.h5',
        'Final Trained Model': 'final_trained_model.h5',
        'Best Fish Model': 'best_fish_model.h5'
    }

# 2. Fungsi Load Model
@st.cache_resource
def load_model_safe(path):
    if not os.path.exists(path):
        return None
    try:
        # Load dengan SafeDense untuk handle error versi
        model = tf.keras.models.load_model(
            path, 
            compile=False, 
            custom_objects={'Dense': SafeDense}
        )
        return model
    except Exception as e:
        st.error(f"Gagal memuat {path}: {str(e)}")
        return None

model = load_model_safe(model_paths[option])

# 3. Main UI
st.title("🐟 Fish Classification System")
st.write(f"Sistem berjalan menggunakan model: **{option}**")

# --- BAGIAN KRUSIAL: DAFTAR LABEL ---
# Ganti nama-nama di bawah ini sesuai urutan folder dataset pas kamu training!
user_labels = ["Ikan Bandeng", "Ikan Mas", "Ikan Nila"] 

uploaded_file = st.file_uploader("Upload gambar ikan...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Gambar Berhasil Diunggah', use_container_width=True)
    
    if model is not None:
        # Preprocessing (ResNet-50 standard)
        img_resized = img.resize((224, 224)) 
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0 

        with st.spinner('Menganalisis...'):
            try:
                predictions = model.predict(img_array)
                num_classes = predictions.shape[1]
                
                # --- LOGIKA ANTI INDEX OUT OF RANGE ---
                # Jika jumlah label yang kita tulis kurang, kita buatkan label otomatis
                if len(user_labels) < num_classes:
                    st.warning(f"Model ini punya {num_classes} output, tapi kamu cuma kasih {len(user_labels)} label. Menggunakan label otomatis.")
                    labels = [f"Class {i}" for i in range(num_classes)]
                else:
                    labels = user_labels

                # Penentuan Hasil
                if num_classes > 1:
                    # Multi-class
                    idx = np.argmax(predictions[0])
                    result_label = labels[idx]
                    confidence = predictions[0][idx] * 100
                else:
                    # Binary (1 neuron)
                    confidence = predictions[0][0] * 100 if predictions[0][0] > 0.5 else (1 - predictions[0][0]) * 100
                    result_label = labels[1] if predictions[0][0] > 0.5 else labels[0]

                # Tampilan
                st.markdown("---")
                c1, c2 = st.columns(2)
                c1.metric("Jenis Ikan", result_label)
                c2.metric("Confidence", f"{confidence:.2f}%")
                st.progress(int(confidence))
                
                # Debugging untuk Naufal (Hapus bagian ini kalau sudah oke)
                with st.expander("Lihat Data Mentah Prediksi (Debug)"):
                    st.write(f"Shape: {predictions.shape}")
                    st.write(f"Array: {predictions}")

            except Exception as e:
                st.error(f"Terjadi kesalahan saat prediksi: {e}")
    else:
        st.error("Model tidak ditemukan. Cek folder atau nama file!")

st.caption("Developed by Naufal Ardra Anabil - 4IA14")