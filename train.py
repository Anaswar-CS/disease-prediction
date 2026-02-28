import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# ── 1. Load cleaned data ──────────────────────────────────
df = pd.read_csv('diabetes_clean.csv')
X = df.drop('Outcome', axis=1)   # Features (inputs)
y = df['Outcome']                 # Target (what we predict)

print("✅ Data loaded!")
print(f"   Training on {len(df)} patients, {X.shape[1]} features\n")

# ── 2. Split into training and testing ────────────────────
# 80% used to TRAIN the model, 20% used to TEST it
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"✅ Split done!")
print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}\n")

# ── 3. Scale the features ─────────────────────────────────
# Makes all numbers on same scale so no feature dominates
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 4. Train 3 different models & compare ─────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM'                : SVC(probability=True, kernel='rbf', random_state=42)
}

print(f"{'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10}")
print("─" * 48)

best_name, best_model, best_acc = None, None, 0

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    acc   = accuracy_score(y_test, preds)
    roc   = roc_auc_score(y_test, model.predict_proba(X_test_sc)[:, 1])
    print(f"{name:<25} {acc:>10.4f} {roc:>10.4f}")
    if acc > best_acc:
        best_acc, best_name, best_model = acc, name, model

# ── 5. Show best model details ────────────────────────────
print(f"\n🏆 Best Model : {best_name}")
print(f"   Accuracy   : {best_acc*100:.2f}%")

preds = best_model.predict(X_test_sc)
print("\n📊 Detailed Report:")
print(classification_report(y_test, preds,
      target_names=['No Diabetes', 'Diabetes']))

# ── 6. Confusion Matrix chart ─────────────────────────────
cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title(f'Confusion Matrix — {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# ── 7. Feature importance chart ───────────────────────────
rf = models['Random Forest']
importance = pd.Series(rf.feature_importances_,
                        index=X.columns).sort_values(ascending=True)
importance.plot(kind='barh', color='steelblue', figsize=(8,5))
plt.title('Which features matter most? (Random Forest)')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# ── 8. Save model & scaler for later use ──────────────────
with open('model.pkl', 'wb') as f: pickle.dump(best_model, f)
with open('scaler.pkl', 'wb') as f: pickle.dump(scaler, f)
with open('features.pkl', 'wb') as f: pickle.dump(X.columns.tolist(), f)

print("\n✅ Model saved! (model.pkl, scaler.pkl, features.pkl)")