# AssetLoom — Phase 0 Offline Mock CLI & Web Pilot

Đây là **bản pilot Phase 0 offline (MOCK)** phục vụ kiểm thử hợp đồng luồng theo `docs/SPEC_V3.md` (không gọi AI/GPU/mạng, không dùng để benchmark chất lượng ảnh hay hiệu năng GPU; giữ nguyên stack dài hạn trong `docs/SPEC_V3.md`).

## Phạm vi kiểm chứng
- Cấu hình đa `ProductionProfile` độc lập (`proj_cel` 256px Godot 4 và `proj_chibi` 128px Unity; không khóa phong cách hay roster 166; đổi profile không lẫn phiên).
- Luồng trọn vẹn: `prompt` → `draft` → duyệt `Character Master` (`approved`, khóa `master_rev` & `master_sha256` bất biến) → sửa vùng trong mask (kéo hình chữ nhật trực quan quy đổi theo rect ảnh thực, giữ chính xác 100% pixel RGBA ngoài mask) → xem trước/sau → tạo pose gắn đúng master đã duyệt → duyệt pose riêng → tải **PNG RGBA** + **manifest JSON** (`width`, `height`, `pivot`, `file_sha256`).
- Bảo mật loopback: chỉ listen `127.0.0.1` / `localhost`, không bật CORS, kiểm `Origin` cho mọi request ghi (`POST`), chỉ dùng ID do server cấp (không nhận đường dẫn tệp từ request), không ghi đè asset đã duyệt hay gói xuất cũ.

## Chạy Web Pilot (loopback local)
```bash
/Users/long/Desktop/CharacterStudio/.venv/bin/python -m prototype.webapp --host 127.0.0.1 --port 18761
```
Sau đó mở `http://127.0.0.1:18761` trên trình duyệt.

## Chạy kiểm thử và CLI Demo (offline)
```bash
# Chạy toàn bộ unittest (CLI core + HTTP Web Pilot)
/Users/long/Desktop/CharacterStudio/.venv/bin/python -m unittest discover -s tests -v

# Chạy demo CLI một lệnh vào thư mục output mới
/Users/long/Desktop/CharacterStudio/.venv/bin/python -m prototype.demo /tmp/assetloom_phase0_demo

# Quét cấu hình PC thật và tự động gợi ý model sinh ảnh theo phong cách game
python3 -m prototype.hardware_advisor --style painterly
```

## Pilot một concept AI thật trên PC

`workers/sdxl_pilot.py` dùng Python 3.12, Torch CUDA và Diffusers với SDXL Base FP16. Chỉ tạo một concept RGB trên RTX 3060; không chạy hàng loạt, không tự duyệt, không tách nền. Cài trong venv riêng của dự án:

```powershell
py -3.12 -m venv .gpu-pilot
$p = ".\.gpu-pilot\Scripts\python.exe"
& $p -m pip install --only-binary=:all: torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $p -m pip install --only-binary=:all: diffusers==0.35.2 transformers==4.55.4 accelerate==1.10.1 Pillow==11.3.0
$env:HF_HOME = "$PWD\.hf-pilot"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:ASSETLOOM_REAL_OUT = "$PWD\real-pilot-20261219"
& $p .\workers\sdxl_pilot.py
```

Dùng thư mục kết quả mới cho từng lần chạy; lần đầu tải trọng số từ nguồn công khai [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). Không gửi prompt đến dịch vụ sinh ảnh. Đóng phiên cũ trước khi mở xem nháp; dùng cùng địa chỉ cố định bằng `python3 -m prototype.webapp --host 127.0.0.1 --port 18761 --real-draft-dir <thư_mục_kết_quả>`. Tham số này chỉ nạp tệp đã kiểm mã băm và giữ nháp AI tách khỏi luồng giả lập.

### Cổng cố định

Ứng dụng mặc định dùng `http://127.0.0.1:18761/`. Nếu cổng bận, ứng dụng báo lỗi và không tự nhảy sang cổng khác. Cổng `0` chỉ dùng trong test nội bộ, không dùng cho lệnh chạy.


## Khung Phase 1 MVP (FastAPI + SQLite WAL + GPU Worker HTTP)
- **GPU Worker tự nhận cấu hình PC** (`workers/gpu_worker.py`, dùng `prototype.hardware_advisor`, không gắn cứng RTX 3060):
  ```bash
  python3 workers/gpu_worker.py --host 127.0.0.1 --port 18770
  ```
- **Backend FastAPI Phase 1** (`backend/app.py`, SQLite WAL + SHA-256 Blob Store + Job Queue + SSE `/api/events`):
  ```bash
  /Users/long/Desktop/CharacterStudio/.venv/bin/python -m backend.app --host 127.0.0.1 --port 18780 --gpu-worker-url http://127.0.0.1:18770
  ```
- **Frontend Phase 1 (React + TypeScript + Vite + Tailwind + Konva)**:
  ```bash
  cd frontend && npm install && npm run dev
  ```
  Mở `http://127.0.0.1:5173` (Vite tự proxy `/api` về Backend FastAPI tại `127.0.0.1:18780`).
