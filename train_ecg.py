import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("📂 Loading ECG dataset...")

# Load training data
train = pd.read_csv('heartbeat_data/mitbih_train.csv', header=None)
test  = pd.read_csv('heartbeat_data/mitbih_test.csv',  header=None)

# Last column is the label
X_train = train.iloc[:, :-1].values
y_train = train.iloc[:,  -1].values.astype(int)
X_test  = test.iloc[:,  :-1].values
y_test  = test.iloc[:,   -1].values.astype(int)

print(f"✅ Loaded! Train: {X_train.shape} | Test: {X_test.shape}")

# ── Class labels ──────────────────────────────────────────
# 0 = Normal
# 1 = Supraventricular (SVT/Arrhythmia)
# 2 = Ventricular (PVC)
# 3 = Fusion beat
# 4 = Unknown/Unclassifiable

class_names = {
    0: 'Normal',
    1: 'Supraventricular (Arrhythmia)',
    2: 'Ventricular (PVC)',
    3: 'Fusion Beat',
    4: 'Unknown'
}

print("\n📊 Class distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"   Class {u} ({class_names[u]}): {c} samples")

# ── Downsample for speed (use 20k samples) ────────────────
print("\n⚡ Sampling 20,000 records for faster training...")
idx = np.random.choice(len(X_train), 20000, replace=False)
X_s = X_train[idx]
y_s = y_train[idx]

# ── Scale ─────────────────────────────────────────────────
scaler = StandardScaler()
X_s_sc       = scaler.fit_transform(X_s)
X_test_sc    = scaler.transform(X_test)

# ── Train ─────────────────────────────────────────────────
print("\n🤖 Training Random Forest on ECG data...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
model.fit(X_s_sc, y_s)

# ── Evaluate ──────────────────────────────────────────────
preds = model.predict(X_test_sc)
acc   = accuracy_score(y_test, preds)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, preds,
      target_names=list(class_names.values())))

# ── Confusion Matrix ──────────────────────────────────────
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=list(class_names.values()),
            yticklabels=list(class_names.values()))
plt.title('ECG Model — Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('ecg_confusion_matrix.png')
plt.show()

# ── Save ──────────────────────────────────────────────────
with open('ecg_model.pkl',  'wb') as f: pickle.dump(model,  f)
with open('ecg_scaler.pkl', 'wb') as f: pickle.dump(scaler, f)

print("\n✅ ECG model saved! (ecg_model.pkl, ecg_scaler.pkl)")
print(f"   Detects: {list(class_names.values())}")