from django.shortcuts import render
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import cv2
import tensorflow as tf
from django.core.files.storage import FileSystemStorage

class CompatibleDense(Dense):
    @staticmethod
    def from_config(config):
        config.pop('quantization_config', None)
        return CompatibleDense(**config)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'prediksi', 'model_pneumonia_mobilenet.h5')

try:
    model = load_model(MODEL_PATH, custom_objects={'Dense': CompatibleDense})
except Exception:
    model = load_model(MODEL_PATH, compile=False, custom_objects={'Dense': CompatibleDense})

def is_likely_xray(file_path):
    """Filter heuristik cepat untuk menolak foto yang jelas bukan X-Ray dada."""
    img_bgr = cv2.imread(file_path)
    if img_bgr is None:
        return False, "File gambar tidak valid atau rusak. Harap unggah file JPG/PNG yang benar."

    # 1. Cek saturasi warna (X-Ray asli hampir sepenuhnya hitam-putih / grayscale)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    avg_saturation = np.mean(hsv[:, :, 1])
    if avg_saturation > 25:
        return False, "Foto terdeteksi berwarna dan bukan citra rontgen (X-Ray). Harap unggah foto X-Ray dada hitam-putih."

    # 2. Cek rasio dimensi (menolak screenshot atau banner yang terlalu panjang/gepeng)
    h, w = img_bgr.shape[:2]
    if min(h, w) == 0:
        return False, "Dimensi gambar tidak valid."
    ratio = max(h, w) / min(h, w)
    if ratio > 2.2:
        return False, "Rasio ukuran gambar tidak sesuai standar foto rontgen dada."

    return True, "OK"

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="out_relu"):
    try:
        # 1. Cari layer MobileNetV2 (base_model) di dalam Sequential model Anda
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break
                
        if base_model is None:
            base_model = model.layers[1]

        # 2. Ambil layer konvolusi terakhir dari MobileNetV2
        conv_layer = base_model.get_layer(last_conv_layer_name)
        
        # 3. Buat sub-model untuk mengekstrak output konvolusi dari base_model
        grad_model = tf.keras.models.Model(
            [base_model.inputs], 
            [conv_layer.output, base_model.output]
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
        print(f"Error Grad-CAM Detail: {e}")
        return None

def halaman_utama(request):
    hasil_diagnosis = None
    file_url = None
    gradcam_url = None
    error_pesan = None
    
    if request.method == 'POST' and request.FILES.get('foto_xray'):
        file_foto = request.FILES['foto_xray']
        
        fs = FileSystemStorage()
        filename = fs.save(file_foto.name, file_foto)
        file_path = fs.path(filename)
        
        # --- VALIDASI FILTER X-RAY ---
        valid_xray, alasan = is_likely_xray(file_path)
        if not valid_xray:
            # Hapus file yang ditolak agar tidak menumpuk di folder media
            if os.path.exists(file_path):
                os.remove(file_path)
            return render(request, 'input.html', {
                'hasil': None,
                'foto_pasien': None,
                'foto_gradcam': None,
                'error_pesan': alasan
            })
        
        file_url = fs.url(filename)
        
        # 1. Buka gambar menggunakan utilitas bawaan Keras
        img = image.load_img(file_path, target_size=(224, 224))
        
        # 2. Ekstrak array
        img_array = image.img_to_array(img)
        img_array_expanded = np.expand_dims(img_array, axis=0)
        input_tensor = tf.constant(img_array_expanded)

        # 3. Lakukan prediksi
        prediksi = model.predict(input_tensor)
        prob_normal = prediksi[0][0]
        prob_pneumonia = prediksi[0][1]

        print("--- HASIL PREDIKSI ---")
        print(f"Probabilitas Mentah [Normal, Pneumonia]: [{prob_normal:.4f}, {prob_pneumonia:.4f}]")
        
        # 4. Evaluasi hasil menggunakan Threshold 95% (0.95)
        if prob_pneumonia > 0.95:
            hasil_diagnosis = "Positif Pneumonia"
            
            heatmap = make_gradcam_heatmap(img_array_expanded, model)
            if heatmap is not None:
                original_img = cv2.imread(file_path)
                if original_img is not None:
                    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
                    heatmap_resized = cv2.GaussianBlur(heatmap_resized, (21, 21), 0)
                    
                    heatmap_colored = np.uint8(255 * heatmap_resized)
                    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
                    
                    superimposed = cv2.addWeighted(original_img, 0.5, heatmap_colored, 0.5, 0)
                    
                    gradcam_filename = "gradcam_" + filename
                    gradcam_path = os.path.join(fs.location, gradcam_filename)
                    cv2.imwrite(gradcam_path, superimposed)
                    gradcam_url = fs.url(gradcam_filename)
        else:
            hasil_diagnosis = "Normal"
            
    return render(request, 'input.html', {
        'hasil': hasil_diagnosis, 
        'foto_pasien': file_url,
        'foto_gradcam': gradcam_url,
        'error_pesan': error_pesan
    })