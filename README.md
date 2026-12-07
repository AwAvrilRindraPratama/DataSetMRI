# Klasifikasi Multi-Kelas Tumor Otak Citra MRI Menggunakan ResNet50 dengan Interpretasi Grad-CAM

**Peneliti:** Aw. Avril Rindra Pratama (`2311102441032`)  
**Program Studi:** S1 Teknik Informatika — Universitas Muhammadiyah Kalimantan Timur (UMKT)  
**Pembimbing:** Abdul Rahim, S.Kom., M.Kom.  
**Versi Repositori:** `v2.0` — Skema **3 Partisi Murni** (*Training – Validation – Testing*, bebas *validation-test leakage*)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AwAvrilRindraPratama/DataSetMRI/blob/main/Notebook_Eksperimen_ResNet50_GradCAM_5Fold.ipynb)

---

## Ringkasan Skema 3 Partisi (1.600 Citra MRI Unik — 0% Duplikasi MD5)

Untuk menjamin validasi eksperimen yang dapat diverifikasi dan bebas dari *selection bias* akibat `EarlyStopping` maupun `ReduceLROnPlateau`, seluruh **1.600 citra MRI** (4 kelas seimbang @ 400 citra, terverifikasi 1.600 *hash* MD5 unik) dibagi menjadi **3 partisi terpisah**:

| Partisi | Proporsi | Total Citra | Per Kelas (`glioma`, `meningioma`, `notumor`, `pituitary`) | Perlakuan |
|---|:---:|:---:|:---:|---|
| **Training** | **64%** | **1.024** | 256 | Augmentasi geometris ringan (*horizontal flip* + rotasi ±10°) |
| **Validation** | **16%** | **256** | 64 | Tanpa augmentasi — khusus dipantau `EarlyStopping` & `ReduceLROnPlateau` |
| **Testing (Murni)** | **20%** | **320** | 80 | Tanpa augmentasi — **dikunci 100% selama pelatihan**, evaluasi final 1× |
| **Total** | **100%** | **1.600** | **400** | **0% duplikasi MD5, 0% *overlap* antar-partisi** |

Pada eksekusi *Stratified 5-Fold Cross-Validation* (`k=5`, `random_state=42`), setiap lipatan mengunci 1 *fold* (**320 citra = 20%**) sebagai **Test Murni**, lalu memecah 4 *fold* sisanya (1.280 citra) secara terstratifikasi 80:20 menjadi **Train Aktif (1.024 citra = 64%)** dan **Validation Internal (256 citra = 16%)**.

---

## Struktur Repositori

```text
DataSetMRI/
├── Notebook_Eksperimen_ResNet50_GradCAM_5Fold.ipynb  # Notebook Colab lengkap (full source code + auto-clone Google Drive)
├── Sc/                                               # Direktori Kode Program Penelitian (Source Code)
│   ├── train_resnet50_gradcam.py                     # Kode utama eksperimen v2.0 (5-Fold CV 3-Partisi + Grad-CAM)
│   └── python.py                                     # Salinan sinkron skrip utama v2.0
├── Training/                                         # 1.024 citra MRI (64% — 4 kelas @ 256 citra)
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── Validation/                                       # 256 citra MRI (16% — 4 kelas @ 64 citra)
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── Testing/                                          # 320 citra MRI (20% — 4 kelas @ 80 citra)
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── requirements.txt                                  # Spesifikasi pustaka sesuai Tabel II.3 Proposal
└── README.md
```

---

## Cara Menjalankan Eksperimen

### 1. Google Colaboratory (Direkomendasikan — GPU T4 ~15–20 menit)
Klik tombol **Open In Colab** di atas, pilih **Runtime → Change runtime type → T4 GPU**, lalu jalankan sel secara berurutan. Sel pertama otomatis:
- Menghubungkan **Google Drive** ke folder penelitian target (`1L2buk51iFJWvF58ATKi3HyZdJkMgLUFB`),
- Melakukan `git clone` repositori ini langsung ke folder Google Drive tersebut,
- Menampilkan seluruh *source code* transparan per tahapan Bab II, dan
- Menyimpan seluruh hasil (*learning curves*, *confusion matrix*, ROC-AUC, Grad-CAM, JSON, tabel CSV/MD, dan ZIP) langsung ke Google Drive.

### 2. Eksekusi Lokal / CLI
```bash
pip install -r requirements.txt
python Sc/train_resnet50_gradcam.py --dataset_dir . --output_dir ./outputs_5fold_3partisi
```
