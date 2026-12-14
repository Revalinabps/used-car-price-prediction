# Paket Deployment GUI Streamlit - Prediksi Harga Jual Mobil Bekas

## Isi Folder:
1. `app.py` : Kode utama antarmuka GUI Streamlit (Prediksi Individu & Batch Prediction CSV).
2. `requirements.txt` : Daftar library Python yang dibutuhkan.
3. `sample_cars.csv` : Contoh file CSV untuk uji coba fitur Batch Prediction.

## Cara Menjalankan di Localhost (VS Code):
1. Ekstrak file ZIP ini ke dalam satu folder di laptop Anda.
2. **Penting:** Unduh file model **`best_car_price_model.pkl`** hasil training dari Google Colab Anda, lalu salin ke dalam folder ini (sejajar dengan `app.py`).
3. Buka terminal di folder tersebut, lalu instal library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Browser akan otomatis terbuka di `http://localhost:8501`.
