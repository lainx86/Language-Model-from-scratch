# Sumber data dan atribusi IndoLM-42M

[Manifest eksperimen](docs/dataset-manifest.json) menyimpan URL sumber,
ukuran dalam byte, SHA-256 (kolom `sha`) dan label lisensi saat pengambilan.
Manifest hanya berisi metadata. Korpus, indeks atribusi per dokumen, dan
checkpoint optimizer tidak disertakan dalam repositori.

## Wikipedia bahasa Indonesia

Terima kasih kepada para kontributor Wikipedia bahasa Indonesia dan tim
Wikimedia. Eksperimen memakai tiga berkas Parquet pada
[snapshot 20231101.id](https://huggingface.co/datasets/wikimedia/wikipedia/tree/c295f8620cf6f3f220912b7d6de0f98f4dc4696d/20231101.id).
Sebanyak 396.156 dari 665.622 artikel lolos sebelum pembagian data.

[Kartu dataset Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia)
mencantumkan [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
dan [GFDL](https://www.gnu.org/licenses/fdl-1.3.html).
[Ketentuan Wikimedia bagian 7](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/en#7._Licensing_of_Content)
juga membahas [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
atribusi dan konten impor. Periksa ketentuan artikel dan riwayat kontributor
sebelum mendistribusikan ulang teks. Pipeline menyimpan URL artikel di kolom
`docs.attribution` pada SQLite lokal.

## Tatoeba

Terima kasih kepada para kontributor [Tatoeba](https://tatoeba.org/).
Dari [ekspor bahasa Indonesia](https://downloads.tatoeba.org/exports/per_language/ind/)
`ind_sentences_detailed.tsv.bz2`, sebanyak 20.038 dari 28.540 kalimat lolos.
[Laman unduhan Tatoeba](https://tatoeba.org/en/downloads) menyatakan lisensi
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/) untuk ekspor
kalimat ini. Pipeline menyimpan ID kalimat dan nama pemilik yang tersedia
secara lokal. URL ekspor berubah isinya secara berkala. Bandingkan hash dengan
manifest sebelum mengklaim reproduksi snapshot yang sama.

## XCOPA Indonesia

[XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa) oleh Edoardo Maria
Ponti dan rekan-rekan, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Lihat [publikasi XCOPA](https://aclanthology.org/2020.emnlp-main.185/).
Subset Indonesia berisi 100 contoh validasi dan 500 contoh uji. Pipeline
memeriksa tumpang tindih teks dengan kedua split dan mengukur akurasi pada
500 contoh uji. Contoh XCOPA tidak dimasukkan sebagai data latih.

## Pemrosesan dan batas penggunaan

Teks dinormalisasi ke NFC, dibersihkan, disaring menurut bahasa dan kualitas,
disamarkan untuk sejumlah pola informasi pribadi, dan dideduplikasi. MinHash
dipakai untuk mencari kemiripan artikel Wikipedia. Filter otomatis dapat
melewatkan data sensitif dan kemiripan antarparagraf.

Lisensi di atas menjelaskan sumber data. Proyek belum menetapkan lisensi
terpisah bagi kode, tokenizer, atau bobot. Dokumentasi ini tidak memastikan
bahwa seluruh kewajiban untuk setiap bentuk distribusi sudah terpenuhi.
