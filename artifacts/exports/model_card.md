# IndoLM-42M

Model bahasa autoregresif untuk eksperimen pelengkapan teks bahasa Indonesia.
Bobot awal diacak. Model belum menjalani instruction tuning atau alignment.
Gunakan [panduan inference](../../README.md) dari direktori utama proyek.

## Arsitektur dan pelatihan

| Komponen | Nilai |
|---|---|
| Parameter unik | 41.562.624 |
| Transformer decoder | 12 lapisan, 8 attention head, dimensi 512 |
| Feed-forward | SwiGLU, dimensi 1.344 |
| Normalisasi dan posisi | RMSNorm dan RoPE |
| Embedding | Bobot input dan output dipakai bersama |
| Tokenizer | Byte-level BPE, 8.192 token termasuk 6 token khusus |
| Konteks | 512 token |
| Optimizer | AdamW, LR puncak 0,0006, warmup 3%, cosine decay |
| Batch | 8 sekuens × 512 token × 4 akumulasi |
| Pelatihan | BF16 mixed precision, 48.828 langkah, sekitar 3,58 epoch |
| Ekspor | FP32 Safetensors, 166.257.144 byte |

Ekspor memerlukan implementasi [LM](../../indolm/model.py) dan
[konfigurasi proyek](../../configs/local.json). Gunakan tokenizer yang
disertakan. Kode memakai format model khusus proyek ini.

## Korpus

[Wikipedia Indonesia dan Tatoeba](../../DATASETS.md) menghasilkan 416.194
dokumen setelah penyaringan. Tokenizer dilatih pada sampel split train.
Jumlah token berikut mencakup batas dokumen.

| Split | Dokumen | Token |
|---|---:|---:|
| Train | 407.781 | 223.171.480 |
| Validation | 4.207 | 2.298.367 |
| Test | 4.206 | 2.340.968 |

## Evaluasi

Checkpoint terbaik berdasarkan loss validasi penuh dicapai pada langkah
terakhir. Loss validasi 2,7210. Pada blok lengkap 512 token di split test,
loss 2,6963 dan perplexity 14,82. Bandingkan perplexity hanya dengan evaluasi
yang memakai tokenizer, korpus, dan pembagian konteks yang sama.

Untuk XCOPA, model memilih lanjutan dengan rata-rata log-probabilitas per
token tertinggi. Hasilnya 271/500 atau 54,2%. Interval kepercayaan normal
95% sekitar 49,8–58,6% mencakup 50%. Hasil ini belum menunjukkan kemampuan
penalaran kausal yang meyakinkan.

Pada [probe sintetis](../../indolm/probes.py), model memilih bentuk yang
diharapkan pada 96 dari 100 pasangan. Sepuluh pola dengan variasi subjek
hanya menguji sebagian kecil tata bahasa. Lihat [metrik JSON](evaluation_report.json).

## Batas penggunaan

Model sering meniru gaya artikel ensiklopedia. Dalam uji generasi, model
pernah menyebut Indonesia sebagai provinsi. Periksa klaim faktual, nama,
angka dan kutipan sebelum menggunakan keluaran. Hindari memasukkan data
pribadi. Potensi hafalan teks, bias, dan konten sensitif belum diaudit
secara menyeluruh.

Lisensi bobot dan tokenizer belum ditentukan. Lihat
[atribusi sumber](../../DATASETS.md) dan [checksum](../../docs/SHA256SUMS).
