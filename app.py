import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model

# ================= KONFIGURASI HALAMAN =================
st.set_page_config(
    page_title="PNEULI-AI | Skrining & Analisis X-Ray",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Styling CSS ringan agar tampilannya bersih & bernuansa medis
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #0f766e;
        font-weight: 600;
        margin-bottom: 1.5rem;
    }
    .info-box {
        background-color: #f0fdfa;
        border-left: 4px solid #0d9488;
        padding: 0.9rem 1.1rem;
        border-radius: 0.5rem;
        color: #134e4a;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ================= LOAD MODEL (DI-CACHE AGAR HEMAT RAM) =================
class CompatibleDense(Dense):
    @staticmethod
    def from_config(config):
        config.pop("quantization_config", None)
        return CompatibleDense(**config)


@st.cache_resource
def load_pneumonia_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "prediksi", "model_pneumonia_mobilenet.h5")
    try:
        return load_model(model_path, custom_objects={"Dense": CompatibleDense})
    except Exception:
        return load_model(
            model_path, compile=False, custom_objects={"Dense": CompatibleDense}
        )


# ================= FUNGSI FILTER X-RAY (OPENCV) =================
def is_likely_xray(img_bgr):
    if img_bgr is None:
        return False, "File gambar tidak valid atau rusak."

    # 1. Cek saturasi warna (X-Ray asli hampir sepenuhnya grayscale)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    avg_saturation = np.mean(hsv[:, :, 1])
    if avg_saturation > 25:
        return (
            False,
            "Foto terdeteksi berwarna dan bukan citra rontgen (X-Ray). Harap unggah foto X-Ray dada hitam-putih.",
        )

    # 2. Cek rasio dimensi (hindari screenshot terlalu panjang/gepeng)
    h, w = img_bgr.shape[:2]
    if min(h, w) == 0:
        return False, "Dimensi gambar tidak valid."
    ratio = max(h, w) / min(h, w)
    if ratio > 2.2:
        return False, "Rasio ukuran gambar tidak sesuai standar foto rontgen dada."

    return True, "OK"


# ================= FUNGSI GRAD-CAM =================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="out_relu"):
    try:
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break
        if base_model is None:
            base_model = model.layers[1]

        conv_layer = base_model.get_layer(last_conv_layer_name)
        grad_model = tf.keras.models.Model(
            [base_model.inputs], [conv_layer.output, base_model.output]
        )

        with tf.GradientTape() as tape:
            x = img_array
            for layer in model.layers:
                if layer == base_model:
                    break
                x = layer(x)

            last_conv_layer_output, base_output = grad_model(x)

            remaining_output = base_output
            hit_base = False
            for layer in model.layers:
                if hit_base:
                    remaining_output = layer(remaining_output)
                if layer == base_model:
                    hit_base = True

            preds = remaining_output
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

        grads = tape.gradient(class_channel, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        return heatmap.numpy()
    except Exception as e:
        st.warning(f"Grad-CAM tidak dapat dibuat: {e}")
        return None


# ================= HEADER UTAMA =================
st.markdown('<div class="main-title">➕ PNEULI-AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Sistem Skrining Gejala & Analisis X-Ray Pneumonia Berbasis AI</div>',
    unsafe_allow_html=True,
)

tab_xray, tab_form = st.tabs(["🩻 Analisis X-Ray / Rontgen", "📋 Form Gejala Klinis"])


# ================= TAB 1: ANALISIS X-RAY =================
with tab_xray:
    st.markdown(
        '<div class="info-box">Unggah foto rontgen dada (Chest X-Ray) berformat JPG/PNG. '
        "Sistem akan memeriksa validitas gambar terlebih dahulu sebelum menjalankan model AI MobileNetV2 & visualisasi Grad-CAM.</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Pilih foto X-Ray dada", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Validasi Filter X-Ray
        valid_xray, alasan = is_likely_xray(img_bgr)
        if not valid_xray:
            st.error(f"**Ditolak:** {alasan}")
            st.image(pil_img, caption="Foto yang ditolak", width=260)
        else:
            if st.button("Mulai Analisis X-Ray", type="primary", use_container_width=True):
                with st.spinner("Memuat model AI & menganalisis citra X-Ray..."):
                    model = load_pneumonia_model()

                    # Resize untuk input model MobileNetV2
                    img_resized = pil_img.resize((224, 224))
                    img_array = np.array(img_resized, dtype=np.float32)
                    img_array_expanded = np.expand_dims(img_array, axis=0)
                    input_tensor = tf.constant(img_array_expanded)

                    prediksi = model.predict(input_tensor)
                    prob_normal = float(prediksi[0][0])
                    prob_pneumonia = float(prediksi[0][1])

                # Hasil Diagnosis
                st.divider()
                if prob_pneumonia > 0.95:
                    st.error(
                        f"### Hasil: Positif Pneumonia (Probabilitas: {prob_pneumonia*100:.2f}%)"
                    )
                    st.write(
                        "Area berwarna merah/kuning pada visualisasi Grad-CAM menandai bagian paru-paru yang paling memengaruhi keputusan model. "
                        "Segera konsultasikan hasil ini ke dokter spesialis paru."
                    )

                    heatmap = make_gradcam_heatmap(img_array_expanded, model)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Citra X-Ray Asli (Full Size)**")
                        st.image(pil_img, use_container_width=True)
                    with col2:
                        if heatmap is not None:
                            heatmap_resized = cv2.resize(
                                heatmap, (img_bgr.shape[1], img_bgr.shape[0])
                            )
                            heatmap_resized = cv2.GaussianBlur(
                                heatmap_resized, (21, 21), 0
                            )
                            heatmap_colored = np.uint8(255 * heatmap_resized)
                            heatmap_colored = cv2.applyColorMap(
                                heatmap_colored, cv2.COLORMAP_JET
                            )
                            superimposed_bgr = cv2.addWeighted(
                                img_bgr, 0.5, heatmap_colored, 0.5, 0
                            )
                            superimposed_rgb = cv2.cvtColor(
                                superimposed_bgr, cv2.COLOR_BGR2RGB
                            )
                            st.markdown("**Visualisasi Grad-CAM (Area Fokus AI)**")
                            st.image(superimposed_rgb, use_container_width=True)
                else:
                    st.success(
                        f"### Hasil: Normal (Probabilitas Normal: {prob_normal*100:.2f}%)"
                    )
                    st.write(
                        "Model AI tidak mendeteksi tanda pneumonia yang signifikan pada citra X-Ray ini. "
                        "Jika pasien masih mengalami gejala pernapasan, tetap disarankan berkonsultasi dengan tenaga medis."
                    )
                    st.markdown("**Citra X-Ray Asli (Full Size)**")
                    st.image(pil_img, width=420)


# ================= TAB 2: FORM GEJALA KLINIS =================
with tab_form:
    st.subheader("Skrining Mandiri Berdasarkan Usia & Gejala")

    age_group = st.radio(
        "Pilih kategori usia pasien:",
        ["Balita & Anak (< 5 Tahun)", "Dewasa (18 - 64 Tahun)", "Lansia (≥ 65 Tahun)"],
    )

    symptom_data = {
        "Balita & Anak (< 5 Tahun)": [
            ("Sianosis (Bibir/kuku membiru) atau Kejang", 0, True),
            ("Dada melekuk ke dalam saat menarik napas", 0, True),
            ("Letargis ekstrim, rewel, atau tidak mau minum", 0, True),
            ("Napas sangat cepat (Takipnea)", 3, False),
            ("Demam disertai batuk/pilek", 1, False),
        ],
        "Dewasa (18 - 64 Tahun)": [
            ("Sesak napas (napas pendek/berat)", 4, False),
            ("Nyeri dada tajam saat tarik napas (Pleuritik)", 4, False),
            ("Demam tinggi (> 38°C)", 3, False),
            ("Batuk berdahak kental (kuning/hijau/darah)", 3, False),
            ("Tubuh lemas ekstrim / Batuk biasa", 1, False),
            ("Punya komorbid (Asma, PPOK, Jantung, Perokok)", 1, False),
        ],
        "Lansia (≥ 65 Tahun)": [
            ("Linglung/Delirium akut mendadak", 0, True),
            ("Penurunan kesadaran berat", 0, True),
            ("Sesak napas berat", 4, False),
            ("Suhu tubuh sangat dingin (Hipotermia)", 3, False),
            ("Sering tersedak saat makan/minum (Risiko Aspirasi)", 3, False),
            ("Lemas berkepanjangan & hilang nafsu makan", 1, False),
            ("Inkontinensia mendadak / sering terjatuh", 1, False),
            ("Punya riwayat Stroke / Jantung / Paru", 1, False),
        ],
    }

    st.markdown("**Centang semua gejala yang dialami:**")
    total_score = 0
    is_emergency = False

    for text, score, emergency in symptom_data[age_group]:
        if st.checkbox(text, key=f"{age_group}_{text}"):
            total_score += score
            if emergency:
                is_emergency = True

    if st.button("Lihat Hasil Skrining", type="primary"):
        if is_emergency:
            st.error(
                "### 🚨 Kegawatdaruratan Medis\nPotensi Pneumonia Berat. Segera bawa ke IGD Rumah Sakit terdekat untuk oksigenasi dan penanganan segera!"
            )
        elif total_score >= 6:
            st.warning(
                "### ⚠️ Suspek Pneumonia (Risiko Tinggi)\nSangat disarankan segera menemui dokter spesialis paru/anak guna melakukan pemeriksaan fisik dan rontgen dada."
            )
        elif total_score >= 3:
            st.info(
                "### 🟡 Kemungkinan ISPA (Risiko Sedang)\nIstirahat cukup, penuhi hidrasi cairan, dan konsultasikan ke dokter jika kondisi tidak membaik dalam 2 hari."
            )
        else:
            st.success(
                "### 🟢 Kondisi Ringan (Risiko Rendah)\nKemungkinan flu ringan biasa. Istirahat yang cukup di rumah, jaga pola makan sehat, dan pantau gejala."
            )

st.divider()
st.caption(
    "Catatan Penting: Hasil dari sistem AI ini bersifat skrining awal dan bukan pengganti diagnosis dokter. Selalu lakukan verifikasi medis dengan tenaga kesehatan profesional."
)