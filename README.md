# qnm_chat

`qnm_chat` adalah program chat inferensi CPU (C murni) untuk berkas model `.qnm` (format `QNM1`). Satu berkas `.qnm` memuat metadata (config/tokenizer) dan bobot tensor, sehingga bisa langsung dijalankan tanpa runtime Python.

Runtime ini mendukung model keluarga Gemma/Gemma4 (sesuai implementasi) dan juga **Llama 3** (`model_type: llama` / `llama3`) untuk model `.qnm` yang dikonversi dengan format yang sesuai.

## Sumber Model

Unduh model Llama 3 QNM dari:

- https://huggingface.co/WiTi4Bit/llama3-8b-cpt-sahabatai-v1-instruct-qnm

Contoh unduh dengan Hugging Face CLI:

```bash
pip install -U huggingface_hub
huggingface-cli download WiTi4Bit/llama3-8b-cpt-sahabatai-v1-instruct-qnm --local-dir ./llama3-8b-cpt-sahabatai-v1-instruct-qnm
```

Atau dengan Git (butuh Git LFS):

```bash
git lfs install
git clone https://huggingface.co/WiTi4Bit/llama3-8b-cpt-sahabatai-v1-instruct-qnm
```

Setelah unduh, pastikan file `model.qnm` ada di dalam folder model.

## Struktur File

- `qnm_chat.c` — program chat/inferensi utama
- `qnm_runtime.c` — runtime tensor/QnM + kernel
- `qnm_runtime.h` — header runtime

## Kompilasi

### Linux (GCC)

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread -o qnm_chat qnm_chat.c qnm_runtime.c -lm
```

### Windows (MinGW/GCC)

```bash
gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread -o qnm_chat.exe qnm_chat.c qnm_runtime.c -lm
```

Catatan:
- Jalankan perintah kompilasi di folder yang berisi `qnm_chat.c`, `qnm_runtime.c`, dan `qnm_runtime.h`.
- Binary Windows menggunakan API Windows untuk mmap/thread; binary Linux menggunakan mmap/pthread.

## Cara Pakai

Format umum:

```bash
./qnm_chat <model.qnm | direktori_model> [opsi]
```

Di Windows:

```powershell
.\qnm_chat.exe .\llama3-8b-cpt-sahabatai-v1-instruct-qnm\model.qnm
```

### Mode interaktif

```bash
./qnm_chat ./llama3-8b-cpt-sahabatai-v1-instruct-qnm
```

Jika argumen adalah direktori, program akan mencari `model.qnm` di dalamnya.

Perintah saat mode interaktif:

- `/help` — tampilkan bantuan
- `/reset` — reset percakapan
- `/system TEKS` — ganti system prompt lalu reset percakapan
- `/temp F` — ubah temperatur
- `/topk N` — ubah top-k
- `/topp F` — ubah top-p
- `/penalty F` — ubah repetition penalty
- `/quit` — keluar

### Mode one-shot (sekali tanya)

```bash
./qnm_chat ./llama3-8b-cpt-sahabatai-v1-instruct-qnm/model.qnm -p "Halo, siapa kamu?"
```

Contoh dengan parameter sampling:

```bash
./qnm_chat ./llama3-8b-cpt-sahabatai-v1-instruct-qnm/model.qnm \
  -p "Jelaskan apa itu machine learning dalam bahasa Indonesia." \
  -n 256 -t 0.7 --top-k 40 --top-p 0.9 --rep-penalty 1.15
```

## Opsi Penting

- `-p, --prompt TEKS` — jawab satu prompt lalu keluar
- `-s, --system TEKS` — system prompt
- `-n, --max-new N` — maksimum token jawaban (default 32000, tetap dibatasi konteks)
- `-t, --temp F` — temperatur (`0` = greedy)
- `--top-k N` — top-k sampling
- `--top-p F` — nucleus sampling
- `--rep-penalty F` — repetition penalty
- `--rep-window N` — window repetition penalty
- `--seed N` — seed RNG (`0` = acak)
- `--ctx N` — ukuran konteks
- `--threads N` — jumlah thread
- `--attention MODE` — `dr9` (default) atau `softmax`
- `--stream` — flush output setiap token
- `-v, --verbose` — info tambahan
- `-h, --help` — bantuan

## Variabel Lingkungan

- `QNM_CHAT_EXACT=1` — paksa dot Q4M x FP32 (lebih presisi, lebih lambat)
- `QNM_CHAT_NO_POPULATE=1` — matikan prefault mmap (berguna untuk model lebih besar dari RAM)

Contoh:

```bash
QNM_CHAT_EXACT=1 ./qnm_chat ./llama3-8b-cpt-sahabatai-v1-instruct-qnm/model.qnm -p "Halo"
```

## Catatan Model Llama 3

- Gunakan model `.qnm` Llama 3 yang dibuat untuk format QNM/QNM1 ini.
- Sumber model yang disediakan: https://huggingface.co/WiTi4Bit/llama3-8b-cpt-sahabatai-v1-instruct-qnm
- Jika Anda mengonversi sendiri dari safetensors, gunakan `master_qnm.py` dengan prosesor `llama3`:

```bash
python3 master_qnm.py <model_dir_safetensors> <output_dir> --model llama3 --bits 4
```

## Lisensi

Lihat header lisensi pada file sumber. Proyek ini dilisensikan untuk penggunaan non-komersial sesuai ketentuan POKDARTIK pada source code.
