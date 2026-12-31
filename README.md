# IndoLM-42M

IndoLM adalah model dasar untuk melanjutkan teks bahasa Indonesia. Model ini
memiliki **41.562.624 parameter** dan dilatih dari bobot acak pada satu RTX 3050
Laptop 6 GB. Tokenizer BPE juga dilatih dari nol.

Model cenderung menulis dengan gaya ensiklopedia. Berikan awal kalimat untuk
dilanjutkan. Model belum dilatih mengikuti instruksi dan dapat mengarang fakta.

[Model card](artifacts/exports/model_card.md) · [Hasil evaluasi](artifacts/exports/evaluation_report.json) · [Sumber dan lisensi](DATASETS.md) · [Panduan training](IMPLEMENTATION.md)

## Jalankan model di CPU

Panduan ini untuk Linux x86_64 dengan Git, [Git LFS](https://git-lfs.com/)
dan [uv](https://docs.astral.sh/uv/getting-started/installation/). CLI memakai
modul Linux `fcntl`. Kamu tidak perlu mengunduh dataset atau melatih ulang model.

Ganti `URL_REPOSITORI` dengan URL HTTPS dari tombol **Code** di GitHub. Jika
repositori sudah di-clone, jalankan `git lfs pull` dari direktori proyek.

```bash
git lfs install
git clone URL_REPOSITORI indolm
cd indolm
git lfs pull
sha256sum -c docs/SHA256SUMS
```

Pastikan kedua file berstatus `OK`. Jika file bobot hanya beberapa ratus byte,
Git baru mengambil penunjuk LFS. Periksa instalasi Git LFS dan akses ke
repositori, lalu ulangi `git lfs pull`.

Pasang dependensi inference dan buat lanjutan pendek dari direktori proyek.

```bash
uv venv --python 3.12.13 .venv
uv pip install --torch-backend=cpu torch==2.10.0 numpy==2.2.6 tokenizers==0.22.1 safetensors==0.6.2
.venv/bin/python -m indolm generate --checkpoint export --cpu --prompt "Di sebuah desa di Jawa Tengah" --max-new-tokens 48
```

Untuk mencoba beberapa kalimat, jalankan perintah berikut. Tekan Enter pada
baris kosong untuk keluar. Setiap prompt diproses secara terpisah.

```bash
.venv/bin/python -m indolm generate --checkpoint export --cpu
```

Gunakan `--temperature 0` untuk selalu memilih token dengan skor tertinggi.
Prompt dan hasil berbagi batas 512 token, termasuk token awal.

## Jalankan model di GPU NVIDIA

Dalam clone baru, gunakan instalasi lengkap ini sebagai alternatif instalasi
CPU. Siapkan GNU Make dan driver NVIDIA yang kompatibel dengan CUDA 12.8.
`make setup` menyinkronkan isi `.venv` dengan lockfile proyek.

```bash
nvidia-smi
make setup
make doctor
make generate ARGS='--checkpoint export --prompt "Indonesia merupakan"'
```

Pilih `--checkpoint export` saat menggunakan bobot dari GitHub. Pilihan
default `best` memerlukan checkpoint training lokal yang tidak disertakan.

## Hasil eksperimen

| Metrik | Hasil |
|---|---:|
| Token pretraining kumulatif | 799.997.952 |
| Durasi pretraining tercatat | 9 jam 28 menit |
| Perplexity pada split test | 14,82 |
| XCOPA Indonesia | 271/500 (54,2%) |
| Pasangan kalimat sintetis | 96/100 |

Interval kepercayaan XCOPA mencakup peluang acak 50%. Skor kalimat sintetis
berasal dari sepuluh pola yang diulang dengan subjek berbeda. Rincian dan
keterbatasan tersedia di [model card](artifacts/exports/model_card.md).

## Lisensi

Belum ada lisensi yang ditetapkan untuk kode, tokenizer atau bobot IndoLM.
Ketentuan tiap sumber data dicatat di [DATASETS.md](DATASETS.md).
