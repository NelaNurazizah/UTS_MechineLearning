from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import io
import base64
import os

app = Flask(__name__)

# Memuat model dan nama fitur
try:
    model = joblib.load('flight_delay_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
except FileNotFoundError:
    print("Pastikan Anda sudah menjalankan model_training.py terlebih dahulu.")
    exit()

# Daftar fitur yang dibutuhkan untuk input manual (non-one-hot)
MANUAL_FEATURES = ['DayOfWeek', 'Time', 'Length', 'Airline', 'AirportFrom', 'AirportTo']

# Fungsi bantuan untuk membuat fitur kategorikal one-hot
def create_one_hot_features(df, feature_names):
    # Pastikan semua fitur kategorikal di-one-hot-encode
    df = pd.get_dummies(df)
    
    # Tambahkan kolom yang hilang (yang ada di pelatihan model tapi tidak di input)
    missing_cols = set(feature_names) - set(df.columns)
    for c in missing_cols:
        df[c] = 0
    
    # Hapus kolom ekstra (yang ada di input tapi tidak di pelatihan)
    extra_cols = set(df.columns) - set(feature_names)
    df = df.drop(list(extra_cols), axis=1, errors='ignore')
    
    # Urutkan kolom sesuai urutan pelatihan model
    df = df[feature_names]
    return df

# Fungsi untuk membuat plot Matplotlib dan mengembalikannya sebagai string base64
def get_plot_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64

# Fungsi untuk membuat plot ROC Curve
def create_roc_plot(y_true, y_pred_proba):
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'Kurva ROC (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Kurva ROC')
    ax.legend(loc="lower right")
    return get_plot_base64(fig), roc_auc

# Fungsi untuk membuat plot Confusion Matrix
def create_conf_matrix_plot(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title('Confusion Matrix')
    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(['Tidak Tunda', 'Tunda'])
    ax.set_yticklabels(['Tidak Tunda', 'Tunda'])

    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    return get_plot_base64(fig), cm.tolist() # Mengubah array numpy ke list untuk ditampilan

# Fungsi untuk membuat plot Feature Importance
def create_feature_importance_plot():
    importances = model.feature_importances_
    
    # Ambil 10 fitur teratas
    sorted_indices = np.argsort(importances)[::-1][:10]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title("Top 10 Feature Importance")
    ax.bar(range(10), importances[sorted_indices], align="center")
    ax.set_xticks(range(10))
    ax.set_xticklabels(np.array(feature_names)[sorted_indices], rotation=45, ha="right")
    ax.set_xlim([-1, 10])
    return get_plot_base64(fig)


@app.route('/', methods=['GET', 'POST'])
def index():
    df_raw = pd.read_csv('Airlines.csv')
    unique_values = {
        'Airline': sorted(df_raw['Airline'].unique().tolist()),
        'AirportFrom': sorted(df_raw['AirportFrom'].unique().tolist()),
        'AirportTo': sorted(df_raw['AirportTo'].unique().tolist()),
        'DayOfWeek': [1, 2, 3, 4, 5, 6, 7]
    }
    return render_template('index.html', unique_values=unique_values)


@app.route('/predict_manual', methods=['POST'])
def predict_manual():
    try:
        # Ambil input manual
        input_data = {
            'DayOfWeek': [int(request.form['day_of_week'])],
            'Time': [int(request.form['time'])],
            'Length': [int(request.form['length'])],
            'Airline': [request.form['airline']],
            'AirportFrom': [request.form['airport_from']],
            'AirportTo': [request.form['airport_to']],
        }
        
        # Buat DataFrame dari input
        input_df = pd.DataFrame(input_data)
        
        # Tambahkan kolom 'Delay' dengan nilai placeholder (tidak digunakan, hanya untuk konsistensi)
        input_df['Delay'] = 0 
        
        # Gabungkan input dengan dataset penuh untuk memastikan semua kategori one-hot terwakili
        df_full = pd.read_csv('Airlines.csv')
        df_full = df_full.drop(['id', 'Flight'], axis=1) # Drop kolom yang tidak digunakan
        
        # Gabungkan input_df ke df_full
        combined_df = pd.concat([df_full, input_df], ignore_index=True)
        
        # One-hot encode seluruh combined_df
        combined_df = pd.get_dummies(combined_df, columns=['Airline', 'AirportFrom', 'AirportTo'])
        
        # Pisahkan input yang sudah di-one-hot-encode
        input_final = combined_df.tail(1).drop('Delay', axis=1)
        
        # Seleksi dan urutkan kolom
        input_processed = create_one_hot_features(input_final, feature_names)
        
        # Prediksi
        prediction = model.predict(input_processed)[0]
        probability = model.predict_proba(input_processed)[0, 1]
        
        # Karena input manual hanya 1 baris, kita tidak bisa membuat grafik.
        # Kita hanya menampilkan hasil prediksi.
        result_text = "TUNDA" if prediction == 1 else "TIDAK TUNDA"
        
        return render_template('results.html', 
                                prediction_mode='manual',
                                result_text=result_text,
                                probability=f'{probability*100:.2f}%')

    except Exception as e:
        return f"Terjadi kesalahan saat prediksi: {e}", 500


@app.route('/predict_dataset', methods=['POST'])
def predict_dataset():
    if 'file' not in request.files:
        return "Tidak ada bagian file di request", 400
    
    file = request.files['file']
    if file.filename == '':
        return "Tidak ada file terpilih", 400
        
    if file and file.filename.endswith('.csv'):
        try:
            # Membaca dataset yang diunggah
            df_uploaded = pd.read_csv(file)
            
            # Pastikan dataset memiliki kolom target 'Delay'
            if 'Delay' not in df_uploaded.columns:
                return "Dataset harus memiliki kolom target 'Delay'", 400
            
            # Drop kolom ID dan Flight jika ada
            df_uploaded = df_uploaded.drop(['id', 'Flight'], axis=1, errors='ignore')
            
            # Pisahkan fitur (X) dan target (y_true) dari dataset yang diunggah
            y_true = df_uploaded['Delay']
            X_uploaded = df_uploaded.drop('Delay', axis=1)
            
            # Gabungkan dengan dataset pelatihan untuk memastikan konsistensi One-Hot Encoding
            df_full = pd.read_csv('Airlines.csv')
            df_full = df_full.drop(['id', 'Flight'], axis=1) 
            
            # Gabungkan fitur dari uploaded df ke df_full
            # Kita hanya menggabungkan kolom-kolom non-numerik (kategorikal)
            # karena one-hot encoding dilakukan pada semua fitur kategorikal
            
            # Ambil semua kolom unik dari kedua dataset untuk One-Hot Encoding
            combined_df = pd.concat([df_full.drop('Delay', axis=1), X_uploaded], ignore_index=True)

            # One-hot encode gabungan
            combined_df = pd.get_dummies(combined_df, columns=['Airline', 'AirportFrom', 'AirportTo'])
            
            # Ambil hanya bagian yang diunggah dan proses
            X_processed = combined_df.tail(len(X_uploaded))
            
            # Seleksi dan urutkan kolom berdasarkan model
            X_processed = create_one_hot_features(X_processed, feature_names)
            
            # Prediksi
            y_pred = model.predict(X_processed)
            y_pred_proba = model.predict_proba(X_processed)[:, 1]
            
            # --- Pembuatan Grafik ---
            roc_plot_b64, roc_auc = create_roc_plot(y_true, y_pred_proba)
            conf_matrix_plot_b64, cm_list = create_conf_matrix_plot(y_true, y_pred)
            feature_importance_plot_b64 = create_feature_importance_plot()
            
            # Hitung akurasi
            accuracy = np.mean(y_pred == y_true)
            
            # Hitung jumlah prediksi keterlambatan
            total_rows = len(y_true)
            delay_count = np.sum(y_pred == 1)
            
            return render_template('results.html',
                                   prediction_mode='dataset',
                                   roc_plot=roc_plot_b64,
                                   auc_value=f'{roc_auc:.4f}',
                                   conf_matrix_plot=conf_matrix_plot_b64,
                                   cm_data=cm_list,
                                   feature_importance_plot=feature_importance_plot_b64,
                                   accuracy=f'{accuracy*100:.2f}%',
                                   total_rows=total_rows,
                                   delay_count=delay_count)

        except Exception as e:
            # os.makedirs('error_logs', exist_ok=True)
            # with open('error_logs/log.txt', 'w') as f:
            #     f.write(str(e))
            return f"Terjadi kesalahan saat memproses file: {e}", 500

    return "Tipe file tidak didukung", 400

if __name__ == '__main__':
    app.run(debug=True)