import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix
import joblib
import io
import base64

# --- Pemuatan Data dan Pra-pemrosesan ---
df = pd.read_csv('Airlines.csv')

# Drop kolom ID dan Flight (tidak relevan untuk prediksi)
df = df.drop(['id', 'Flight'], axis=1)

# Mengubah fitur kategorikal menjadi numerik (One-Hot Encoding)
df = pd.get_dummies(df, columns=['Airline', 'AirportFrom', 'AirportTo'])

# Definisikan Fitur (X) dan Target (y)
X = df.drop('Delay', axis=1)
y = df['Delay']

# Simpan daftar kolom fitur untuk input manual di Flask
feature_names = X.columns.tolist()
joblib.dump(feature_names, 'feature_names.pkl')

# Pembagian data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Pelatihan Model Random Forest ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Evaluasi dan Penyimpanan Hasil ---

# Prediksi probabilitas (diperlukan untuk kurva ROC)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Simpan model
joblib.dump(model, 'flight_delay_model.pkl')
print("Model Random Forest telah disimpan sebagai 'flight_delay_model.pkl'")