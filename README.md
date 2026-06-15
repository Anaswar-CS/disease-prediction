# 🏥 Medical AI Analyzer

> A Python-powered medical AI web app combining diabetes risk prediction and ECG arrhythmia detection — built with Scikit-learn, OpenCV, and Streamlit.

⚠️ **Disclaimer:** This tool is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 🔬 Features

### 🩺 Diabetes Risk Predictor
- **Dataset:** Pima Indians Diabetes Dataset (Kaggle)
- **Models tested:** Logistic Regression, SVM, Random Forest
- **Best accuracy:** 77.92% (Random Forest)
- Upload a patient report (PDF or TXT) → values **auto-fill** the form
- Outputs a risk score, key contributing risk factors, and actionable recommendations

### ❤️ ECG Heart Analyzer
- **Dataset:** MIT-BIH Arrhythmia Dataset (20,000+ ECG signals)
- **Detects:** Normal Rhythm, SVT (Supraventricular Tachycardia), PVC (Premature Ventricular Contractions), Fusion Beats
- Upload a real hospital ECG image → AI **extracts the waveform** and predicts the condition
- Outputs heart rate estimate, RR-interval variability, and a clinical summary

---

## 🛠️ Tech Stack

| Purpose | Library |
|---|---|
| ML Models | Scikit-learn |
| Web App | Streamlit |
| Image Processing | OpenCV |
| Signal Processing | SciPy |
| Data Handling | Pandas, NumPy |
| Dataset Access | Kaggle API |
| Report Parsing | PyPDF2 / pdfplumber |

---

## 📸 Screenshots

> _Add screenshots here_

| Diabetes Predictor | ECG Analyzer |
|---|---|
| ![Diabetes]() | ![ECG]() |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip
- Kaggle account (for dataset download)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/medical-ai-analyzer.git
   cd medical-ai-analyzer
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux/macOS
   venv\Scripts\activate         # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up Kaggle API credentials:
   - Download your `kaggle.json` from [kaggle.com/account](https://www.kaggle.com/account)
   - Place it at `~/.kaggle/kaggle.json`

5. Download datasets:
   ```bash
   python scripts/download_data.py
   ```

6. Train the models:
   ```bash
   python train/train_diabetes.py
   python train/train_ecg.py
   ```

7. Run the app:
   ```bash
   streamlit run app.py
   ```

---

## 📂 Project Structure

```
medical-ai-analyzer/
├── app.py                    # Main Streamlit app entry point
├── pages/
│   ├── diabetes_predictor.py # Diabetes risk prediction page
│   └── ecg_analyzer.py       # ECG heart analyzer page
├── train/
│   ├── train_diabetes.py     # Model training — diabetes
│   └── train_ecg.py          # Model training — ECG
├── models/
│   ├── diabetes_model.pkl    # Saved Random Forest model
│   └── ecg_model.pkl         # Saved ECG classifier
├── utils/
│   ├── pdf_parser.py         # PDF/TXT report value extractor
│   ├── ecg_processor.py      # ECG waveform extraction (OpenCV + SciPy)
│   └── risk_analyzer.py      # Risk scoring & recommendations
├── scripts/
│   └── download_data.py      # Kaggle dataset downloader
├── data/                     # Raw & processed datasets (gitignored)
├── requirements.txt
└── README.md
```

---

## 📊 Model Performance

### Diabetes Predictor

| Model | Accuracy |
|---|---|
| Logistic Regression | ~74% |
| SVM | ~76% |
| **Random Forest** | **77.92%** ✅ |

### ECG Arrhythmia Classifier

| Class | Description |
|---|---|
| N | Normal Rhythm |
| SVT | Supraventricular Tachycardia |
| PVC | Premature Ventricular Contractions |
| F | Fusion Beats |

---

## 🧠 What I Learned

- Building an end-to-end ML pipeline from raw data to a deployed web app
- Real-world data cleaning: missing values, outliers, and class imbalance
- Signal processing for ECG waveform extraction using OpenCV and SciPy
- Designing multi-page Streamlit apps with file upload and dynamic UI

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License. 

> Built with ❤️ for the intersection of AI and healthcare
