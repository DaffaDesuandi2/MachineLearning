## Cara Menjalankan MindCare secara Lokal

### Prasyarat

- Python
- Node.js dan npm
- Git
- Model artifacts dan preprocessing pipeline tersedia

### 1. Clone Repository

Clone repository, kemudian pindah ke branch integrasi:

```bash
git switch feature/mindcare-web-integration
```

### 2. Setup Python Environment

Jalankan dari root proyek menggunakan PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 3. Menjalankan Backend

Buka terminal pertama:

```powershell
cd backend
$env:USE_MOCK_MODEL="false"
python -m uvicorn app.main:app --reload --port 8000
```

Backend tersedia di:

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- Health Check: http://localhost:8000/api/v1/health

Pastikan health check menampilkan `model_loaded: true`.

### 4. Menjalankan Frontend

Buka terminal kedua dari root proyek:

```powershell
cd frontend
npm ci
```

Buat file `.env.local` di dalam folder `frontend` dengan isi:

```env
VITE_API_URL=http://localhost:8000/api/v1
```

Kemudian jalankan:

```powershell
npm run dev
```

Akses website melalui http://localhost:5173.

### 5. Production Build Frontend

```powershell
npm run build
```

### 6. Catatan

- Backend dan frontend harus berjalan secara bersamaan.
- Pastikan model artifacts dan preprocessing pipeline tersedia sebelum menjalankan backend.
- Gunakan profil fiktif untuk pengujian.
- MindCare merupakan prototipe akademik, bukan alat diagnosis klinis.
- Konfigurasi Docker dan deployment publik belum diselesaikan.
