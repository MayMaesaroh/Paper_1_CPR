# Verifikasi model Paper 1 CPR untuk IJSE CV Inara

Paket ini mendampingi draft **Constraint Modeling and Verification for Commitment Preserving Collaborative Order Recovery**.

## Isi

- Naskah Word dan PDF serta catatan revisi bahasa Indonesia berada pada direktori utama paket.
- `reproducibility/verify_model.py` berisi generator, formulasi MILP, enumerasi, dan validator prosedural.
- `reproducibility/verification/cases.json` berisi seluruh parameter 256 kasus.
- `results.json` dan `results.csv` memuat status dan biaya setiap kasus.
- `mutation_checks.json` dan `mutation_checks.csv` memuat hasil perubahan harga dan ongkir.
- `metadata.json` mencatat versi Python, NumPy, SciPy, HiGHS, dan hash skrip yang dijalankan.

## Menjalankan ulang

Gunakan Python 3.12 dan lingkungan virtual. Dari direktori paket:

```bash
python -m venv .venv
# Aktifkan lingkungan virtual sesuai sistem operasi Anda.
python -m pip install -r reproducibility/requirements.txt
python reproducibility/verify_model.py
```

Skrip membuat atau memperbarui direktori `reproducibility/verification` dan memeriksa kesetaraan kedua jalur dengan assertion. Salin keluaran sebelumnya jika ingin mempertahankan salinan hasil lama sebelum menjalankan ulang. Perbedaan alokasi optimum dapat diterima selama status dan biaya optimum sama. Implementasi memakai `scipy.optimize.milp` dengan backend HiGHS bawaan SciPy; tidak memerlukan lisensi solver komersial.

## Hasil eksekusi yang disertakan

- 243 kombinasi grid dan 13 kasus batas = 256 kasus sintetis.
- 32 kasus layak dan 224 tidak layak; tidak ada status UNKNOWN.
- Kesepakatan status dan biaya optimum: 256 dari 256 kasus.
- Witness dari 32 kasus layak lolos validator prosedural.
- 64 perubahan harga atau ongkir pelanggan ditolak.
- Enumerasi memeriksa 6.104 kandidat lengkap setelah penyaringan kesetaraan jumlah.
- Biaya memakai satuan sintetis Rp1.000; bukan observasi harga merchant.

## Batas interpretasi

Ini adalah verifikasi terbatas model kendala, bukan implementasi algoritma selective CPR, bukan benchmark 300 instance disertasi, bukan eksperimen LLM, dan bukan bukti keunggulan terhadap algoritma pembanding. Sebagian besar kasus mempunyai dua pesanan, satu SKU, dan dua penolong. Jalur enumerasi tidak membaca matriks MILP, tetapi menggunakan validator prosedural yang sama untuk memeriksa witness sehingga independensinya terbatas pada representasi aljabar.

Angka dihasilkan pada lingkungan kerja saat revisi 15 November 2026. Penulis perlu menjalankan ulang, memahami, dan mengaudit asumsi serta hasil sebelum menggunakannya dalam pengajuan publikasi.

## Lingkungan eksekusi asal

Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, HiGHS 1.8.0, Linux x86_64. Presolve aktif, relative MIP gap 0, batas 30 detik per solver call, jumlah thread mengikuti default pustaka. Karena tidak ada klaim runtime, hasil ini tidak digunakan untuk membandingkan kecepatan perangkat.
