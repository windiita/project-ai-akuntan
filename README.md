# 🏛️ AI CASHFLOW PREDICTOR – AI Prediksi Arus Kas dan Kebutuhan Keuangan Daerah

Aplikasi dashboard interaktif berbasis **Streamlit**, **Plotly**, dan **Google Gemini (`google-genai`)** untuk memantau, memprediksi arus kas daerah, mensimulasikan skenario fiskal, menganalisis kebutuhan cadangan/pembiayaan kas, serta berkonsultasi langsung dengan AI Analis Keuangan.

## ✨ Fitur Utama
- **Fleksibel Sumber Data**: Mendukung upload file **Excel (`.xlsx`, `.xls`)** maupun **CSV (`.csv`)**, serta dilengkapi data contoh bawaan (`anggaran.csv`) dan tombol download template Excel.
- **Mapping Kolom & Satuan Otomatis + Fleksibel**: Mendeteksi otomatis kolom tanggal, pendapatan/kas masuk, belanja/kas keluar, dan kategori (bisa disesuaikan di sidebar), serta konversi skala angka otomatis (`Penuh`, `Rb`, `Jt`, `M`, `T`).
- **Dua Mode Analisis**:
  - **Mode Time-Series Arus Kas Daerah**: Tren historis, surplus/defisit per periode, pola musiman bulanan, akumulasi saldo kas, dan prediksi 3–24 periode ke depan (*Trend + Musiman*, *Moving Average*, *Regresi Linear*).
  - **Mode Kategori (Budget vs Actuals)**: Jika dataset tidak memiliki kolom tanggal (mis. `Category, Budget, Actual`), otomatis menampilkan analisis *Variance*, *Variance %*, dan proyeksi kebutuhan periode berikutnya.
- **Simulasi Skenario & Kebutuhan Keuangan Daerah**: Slider simulasi pertumbuhan pendapatan/perubahan belanja, saldo kas awal, target cadangan kas minimum, serta perbandingan skenario **Optimis vs Aktif vs Pesimis** dan export hasil prediksi ke `.xlsx`.
- **Analisis & Chat AI (Google Gemini `gemini-2.5-flash`)**: Ringkasan eksekutif otomatis, deteksi periode krisis likuiditas, rekomendasi fiskal, dan chat interaktif.

## 🚀 Cara Menjalankan Secara Lokal

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Atur Gemini API Key**
   Salin `.env.example` menjadi `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(Atau masukkan langsung di kolom API Key pada sidebar aplikasi saat dijalankan.)*
3. **Jalankan Streamlit**
   ```bash
   streamlit run app.py
   ```

## ☁️ Cara Deploy ke GitHub & Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, `anggaran.csv`, `.env.example`, `.gitignore`, dan `README.md` ke repository GitHub Anda (**jangan** upload file `.env`).
2. Buka [share.streamlit.io](https://share.streamlit.io/), login dengan GitHub, klik **Create app** → pilih repository & main file `app.py`.
3. Buka **Advanced settings → Secrets**, lalu isi:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
4. Klik **Deploy**.
