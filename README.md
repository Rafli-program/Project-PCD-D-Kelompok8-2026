# Project-PCD-D-Kelompok8-2026
Tugas Project Besar PCD 2026

# Modifikasi NEWMMF dengan Adaptive Median Filtering (NEWMAMF)

Implementasi algoritma **Neighborhood Expansion Weighted Mean-Median Filter with Adaptive Median Filtering (NEWMAMF)** untuk reduksi *salt-and-pepper noise* berdensitas tinggi (50%–90%) pada citra *grayscale* 8-bit, beserta metode pembanding **NEWMMF** dan **Adaptive Median Filter (AMF)**.

## Anggota Kelompok
* **Daniel Ferdian Napitupulu** — (L0124008)
* **Rafli Ahmad** — (L0124030)
* **Imam Dian Firmansyah** — (L0124150)
* **Hesa Khansa Arka** — (L0124158)
         
## Struktur File
* `newmamf.py` — Implementasi metode usulan **NEWMAMF** (Fase 1 *weighted mean* iteratif + Fase 2 AMF selektif $3\times3$ hingga $7\times7$ tanpa Level B).
* `newmmf.py` — Implementasi metode dasar **NEWMMF**.
* `helpers.py` — Fungsi bantu pemrosesan citra dan indeks tepi.
* `metrics.py` — Perhitungan metrik evaluasi **PSNR**, **SSIM**, dan **EPI**.
* `protocol.py` — Skenario pengujian derau *salt-and-pepper* (50%–90%) pada 20 *random seed*.
* `utils.py` — Utilitas pembacaan citra uji (*Peppers*, *Baboon*, *Barbara*) dan penyimpanan hasil.

## Kebutuhan Pustaka (Dependencies)
Pastikan pustaka Python berikut sudah terpasang sebelum menjalankan kode:

```bash
pip install numpy numba scikit-image opencv-python matplotlib
