# Sistem Rekomendasi Game Simulasi Steam

Sistem rekomendasi game simulasi pada platform Steam berdasarkan genre pendamping, tag, dan batasan harga menggunakan algoritma Cosine Similarity berbasis Content-Based Filtering.

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data

Dataset berasal dari Kaggle (Steam Games Dataset, Maret 2025). Setelah pembersihan dan penyaringan genre Simulation, diperoleh 4.128 game simulasi.

## Evaluasi

Precision@5 sebesar 0,888 (88,8%) dari 100 game uji. Rekomendasi dianggap relevan apabila memiliki minimal tiga tag yang sama dengan game uji.
