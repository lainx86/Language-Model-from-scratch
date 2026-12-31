# Melatih ulang IndoLM

Untuk mencoba bobot yang disertakan, ikuti [README](README.md). Panduan ini
untuk eksperimen baru. Gunakan clone terpisah agar hasil ekspor eksperimen
sebelumnya tetap utuh.

## Persiapan

Gunakan Linux x86_64, uv, GNU Make dan GPU NVIDIA dengan driver kompatibel
CUDA 12.8. Eksperimen acuan memakai RTX 3050 Laptop 6 GB dan RAM 16 GB.
Siapkan sekitar 35 GiB kosong untuk instalasi dan data. Pipeline memeriksa
cadangan disk 10 GiB. Periksa [konfigurasi](configs/local.json) sebelum mulai.

```bash
nvidia-smi
make setup
make doctor
make test
TEST_BPE=1 make test
```

Target setup menyinkronkan dependensi dari requirements.txt. Jika mengubah
requirements.in, perbarui lockfile secara eksplisit dengan
`uv pip compile requirements.in --torch-backend=cu128 --generate-hashes -o requirements.txt`.

## Data

Baca [ketentuan sumber](DATASETS.md). Jalankan `make prepare-data` untuk
seluruh tahap atau jalankan satu per satu agar bisa memeriksa hasil antara.

```bash
.venv/bin/python -m indolm data download
.venv/bin/python -m indolm data prepare
cat data/clean.json
.venv/bin/python -m indolm tokenizer train
.venv/bin/python -m indolm data tokenize
.venv/bin/python -m indolm data validate
```

Bandingkan hash di data/raw/manifest.json dengan [manifest acuan](docs/dataset-manifest.json).
Revisi Wikipedia dikunci. Revisi XCOPA dipilih saat unduhan awal dan
ekspor Tatoeba dapat berubah. Batas unduhan 1 GiB menghitung payload dataset
termasuk retry, di luar instalasi dependensi dan metadata.

SQLite menyimpan transaksi per 512 dokumen. Pembagian train, validation dan
test memakai hash isi dengan target 98/1/1. Audit sampel sebelum melanjutkan.
Ulangi perintah yang terputus untuk melanjutkan. Merge BPE yang terputus
diulang dari awal. Token disimpan dalam shard uint16 dan offset uint64.

## Benchmark dan training

```bash
make benchmark
cat runs/recommendation.json
```

Benchmark melatih bobot sementara. Lihat runs/trials.json dan runs/thermal.jsonl
untuk memeriksa throughput, suhu dan loss. Konfigurasi yang dipilih dapat
berbeda menurut mesin dan korpus. Anggaran bawaan mencakup dua jam benchmark,
95 jam training termasuk validasi dan tiga jam evaluasi GPU. Pemeriksaan
dilakukan berkala dan tidak mencakup inference interaktif.

Mulai satu kali dengan `make train`. Tekan Ctrl+C sekali dan tunggu sampai
checkpoint selesai disimpan. Gunakan perintah berikut untuk melanjutkan.

```bash
make train ARGS="--resume latest"
```

Gunakan `--resume previous` jika checkpoint terbaru rusak. Simpan data,
runs, konfigurasi dan versi kode bersama. Perubahan isi training.py atau
model.py, termasuk spasi, dapat membuat pemeriksaan signature gagal.
Jangan mengulang benchmark di tengah training.

## Evaluasi dan ekspor

```bash
make report
make evaluate
make export
```

Grafik dan CSV berada di reports/. Metrik dan sampel ada di runs/.
Evaluasi memakai best.pt dan membutuhkan data lokal. **Ekspor menimpa
artifacts/exports/**, termasuk model card. Perbarui model card, metrik,
manifest dan checksum sesuai eksperimen baru sebelum membagikannya.

## Pemeriksaan Git LFS

Jalankan `git lfs install` sebelum menambahkan bobot ke Git. Periksa
`git lfs ls-files` dan `git status --short` sebelum commit. Hanya
artifacts/exports/model.safetensors yang dikonfigurasi sebagai objek LFS.
