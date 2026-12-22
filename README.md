# AssetLoom — 2D Game Asset Production Studio

**AssetLoom** là bộ công cụ sản xuất asset 2D cho game theo đặc tả [`docs/SPEC_V3.md`](docs/SPEC_V3.md), được thiết kế để giải quyết bài toán **giữ nhất quán nhân vật** từ concept đến sprite/atlas sẵn sàng cho **Godot 4**, **Unity** và **cocos2d-x** mà không khóa cứng thể loại hay số lượng nhân vật.

## Điểm nổi bật theo từng Phase

- **Hardware-Aware Model Advisor (`backend/hardware_advisor.py`)**:
  - Tự động đọc cấu hình phần cứng thật của máy (OS, CPU, RAM, ổ trống, GPU NVIDIA CUDA / AMD ROCm / Apple Silicon MPS / CPU).
  - Gợi ý model sinh ảnh phù hợp theo cấu hình máy + phong cách game (`cel_shading`, `painterly`, `chibi`, `pixel_art`), kèm độ phân giải an toàn, `precision`, `steps`, cờ tiết kiệm VRAM (`enable_model_cpu_offload`, `enable_vae_tiling`, `enable_attention_slicing`) và ghi chú **license thương mại**.
- **Phase 0 — Offline Mock CLI & Web Pilot (`prototype/`)**:
  - Kiểm chứng hợp đồng luồng `prompt → draft → approve Character Master (khóa master_rev & SHA-256) → sửa vùng mask → tạo pose bám master → export PNG RGBA + manifest JSON`.
  - Hỗ trợ trình xem nháp AI thật tách biệt (`--real-draft-dir`) và cổng cố định `127.0.0.1:18761`.
- **Phase 1–2 — FastAPI Backend, GPU Worker HTTP & Mask/Infill (`backend/`, `workers/gpu_worker.py`)**:
  - **SQLite (WAL mode)** + **Content-Addressed SHA-256 Blob Store** bất biến, tách bạch tuyệt đối `draft` và `approved`, tự phục hồi job gián đoạn khi restart server và không ghi đè gói xuất cũ.
  - **GPU Worker HTTP độc lập** (`workers/gpu_worker.py`) tích hợp `hardware_advisor`, tự giải phóng VRAM khi chuyển pipeline, hỗ trợ cả SDXL/SD1.5 lẫn FLUX.1-schnell và hook IP-Adapter cho `/generate/pose`. Khi thiếu `torch`/`diffusers`, trả **HTTP 503** báo lỗi thật (không giả lập ảnh).
  - **Xử lý ảnh & Mask (`backend/image_ops.py`)**: hỗ trợ mask chữ nhật & cọ tự do (`mask_b64`), infill trước inpaint, **đổi màu bằng code (`/api/assets/{id}/recolor`)**, **tách nền Sprite RGBA + khử viền xanh (`/api/assets/{id}/cutout`)**, bảo toàn **100% từng pixel RGBA ngoài `mask + feather_px`**, và nhúng provenance JSON vào PNG **`iTXt` chunk (UTF-8, schema replay v2)** kèm đọc tương thích ngược `tEXt` v1.
  - **Hàng đợi Job nền + SSE (`/api/events`)** kèm keep-alive heartbeat; tải trực tiếp gói xuất qua `/api/exports/{id}/png` và `/api/exports/{id}/manifest`.
- **Phase 3 — Character Bible, CPU Auto-QA & Production Planner (`backend/qa_metrics.py`)**:
  - **Character Bible**: lưu `canonical_prompt`, bảng màu khóa hex, turnaround và liên kết `master_asset_id` đã duyệt; nạp nhanh prompt & bảng màu vào Studio.
  - **CPU Auto-QA** (chạy thuần CPU, không tranh VRAM): đo tỉ lệ alpha, kiểm tra chạm biên, phát hiện viền xanh (`green_spill`), độ lệch chân so với pivot, `silhouette_iou` **đã căn neo**, **CPU visual embedding similarity**, **đo sai lệch ngoài vùng mask** và khoảng cách bảng màu khóa.
  - **Máy tính kế hoạch động**: ước tính giờ GPU, giờ duyệt tay, dung lượng PNG và cảnh báo vượt trần ngân sách theo từng `ProductionProfile`.
- **Phase 4–6 — Animation Atlas, VFX Overlay & UI 9-Slice (`backend/phase4_6.py`)**:
  - **Animation Atlas Packer**: đóng gói từ **nhiều khung pose `approved` thật (`clip_asset_ids`)** hoặc fallback biến đổi code thành spritesheet PNG RGBA (nhúng provenance) + Frame Map JSON tương thích Godot 4 / Unity.
  - **VFX Overlay Generator**: tạo lớp hiệu ứng kỹ năng tách rời sprite (`wave`, `drum`, `ink`, `slash`, `burst`) + `timing.json`.
  - **UI 9-Slice Slicer**: chỉ xuất từ asset `approved`, hỗ trợ 4 lề độc lập (`L/R/T/B`), tạo ảnh preview kéo giãn và xuất cấu hình `StyleBoxTexture` (Godot 4) + `unity_sprite_border` (Unity).
- **Frontend Studio (`frontend/`)**:
  - **React 19 + TypeScript + Vite + Tailwind CSS + Konva**, hỗ trợ vẽ mask cọ tự do (Undo/Redo, Zoom, Touch) / hình chữ nhật, **So sánh phiên bản (Slider / Song song)**, **Hàng đợi duyệt (Review Queue)**, **mặc định tạo dự án trung tính (`my_game_project`, `cel_shading`, `256px`, `12 FPS`) kèm nút chọn mẫu Sử Việt (opt-in)**, cấu hình đầy đủ Production Profile, chọn model theo PC, SSE realtime, Character Bible, CPU Auto-QA, Recolor/Cutout và xuất Multi-Frame Atlas / VFX / 9-Slice.

---

## Cấu trúc thư mục

```text
AssetLoom/
├── backend/                  # FastAPI Phase 1-6 (SQLite WAL, SHA-256 blobs, image_ops, QA, Atlas/VFX/9-Slice)
├── frontend/                 # React + TypeScript + Vite + Tailwind + Konva Studio UI
├── prototype/                # Phase 0 offline mock CLI/Web Pilot & Hardware Advisor
├── scripts/                  # Script khởi chạy loopback trên Windows (assetloom-win.ps1)
├── assetloom.cmd             # Launcher 1 lệnh trên Windows gọi scripts/assetloom-win.ps1
├── workers/                  # GPU Worker HTTP (gpu_worker.py), SDXL pilot & SVHK bulk/Godot QA workers
├── tests/                    # Bộ kiểm thử unit & integration tests (backend, provenance, prompt, CI/bootstrap)
└── docs/                     # SPEC_V3.md, THIRD_PARTY.md và các báo cáo QA thực tế
```

---

## Hướng dẫn chạy nhanh

### 1. Chạy Studio đầy đủ (Phase 1–6)

**Windows (1 lệnh loopback, mặc định không tự tải model):**

```powershell
# Khởi chạy Worker + Backend + Frontend trên 127.0.0.1 (tái sử dụng .venv, node_modules và SQLite DB)
.\assetloom.cmd

# Chỉ chạy kiểm tra smoke & tắt sạch tiến trình con
.\assetloom.cmd -SmokeOnly -TimeoutSec 60
```

**Chạy thủ công (macOS / Linux / Windows):**

```bash
# Cài dependency backend CPU-safe đã khóa phiên bản xác định (Windows/macOS/Linux) vào môi trường ảo (một lần)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\pip.exe install -r requirements.txt
# macOS / Linux:      .venv/bin/pip install -r requirements.txt

# Terminal 1: Khởi động GPU Worker (tự nhận cấu hình PC/Mac qua hardware_advisor; dùng --comfyui-url cho ComfyUI cục bộ)
python workers/gpu_worker.py --host 127.0.0.1 --port 18770

# Terminal 2: Khởi động Backend FastAPI (SQLite WAL + SHA-256 + SSE)
python -m backend.app --host 127.0.0.1 --port 18780 --gpu-worker-url http://127.0.0.1:18770

# Terminal 3: Khởi động Frontend Studio (http://127.0.0.1:5173)
cd frontend && npm install && npm run dev
```

> Vite dev server tự proxy `/api` về Backend FastAPI tại `http://127.0.0.1:18780`.

### 2. Quét cấu hình PC & gợi ý model qua CLI

```bash
python -m backend.hardware_advisor --style painterly
# (tương thích ngược: python -m prototype.hardware_advisor --style painterly)
# Các phong cách hỗ trợ: cel_shading | painterly | chibi | pixel_art
```

### 3. Chạy Phase 0 Web Pilot (offline mock)

```bash
python -m prototype.webapp --host 127.0.0.1 --port 18761
```

Mở `http://127.0.0.1:18761/`. Cổng mặc định là cố định; nếu cổng bận ứng dụng sẽ báo lỗi rõ ràng và không tự nhảy sang cổng khác.

### 4. Chạy kiểm thử & build

```bash
# Toàn bộ Python unit & integration tests
python -m unittest discover -s tests -v

# Chạy benchmark Phase 0 D4 (3 phong cách thật) chống lại GPU Worker đang chạy
python workers/benchmark_d4_pilot.py --worker-url http://127.0.0.1:18770

# Kiểm thử hồi quy Frontend & build TypeScript + Vite
cd frontend && node --experimental-strip-types tests/ui_state_regression.test.ts && npm run build
```

---

## Cài đặt môi trường GPU trên PC Windows (NVIDIA CUDA)

Để chạy suy luận AI thật trên PC có GPU NVIDIA (ví dụ RTX 3060 12 GB):

```powershell
py -3.12 -m venv .gpu-pilot
$p = ".\.gpu-pilot\Scripts\python.exe"
& $p -m pip install --only-binary=:all: torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $p -m pip install --only-binary=:all: diffusers==0.35.2 transformers==4.55.4 accelerate==1.10.1 Pillow==11.3.0
$env:HF_HOME = "$PWD\.hf-pilot"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"

# Chạy GPU Worker HTTP tự chọn model & memory flags theo cấu hình GPU thật
& $p .\workers\gpu_worker.py --host 127.0.0.1 --port 18770
```

## CI, Phạm vi Coverage & Windows UTF-8

- **GitHub Actions CI (`.github/workflows/ci.yml`)**:
  - **Backend (`backend-tests-coverage`)**: Chạy toàn bộ `unittest` với `.coveragerc` (`relative_files = True`), xuất báo cáo XML (`artifacts/backend-coverage.xml` với `<source>.</source>`) và HTML. **Phạm vi coverage Backend** bao gồm `backend/`, `prototype/`, `workers/gpu_worker.py` và `workers/benchmark_d4_pilot.py`; loại trừ `tests/*` và các script pilot lẻ theo dự án trong `workers/pilots/*`. Các nhánh suy luận CUDA trực tiếp (`torch`/`diffusers`) được kiểm chứng trên máy GPU cục bộ thay vì CPU runner.
  - **Frontend (`frontend-tests-build`)**: Chạy regression tests kèm `--experimental-test-coverage`, chuẩn hóa toàn bộ dòng `SF:` trong `artifacts/frontend-coverage.lcov` sang đường dẫn tương đối theo repo (`SF:frontend/...`), và kiểm tra build `tsc -b && vite build`. **Phạm vi coverage Frontend** hiện đo logic trạng thái thuần (`frontend/src/uiState.ts` và `frontend/tests/`).
  - **Windows Smoke (`windows-bootstrap-smoke`)**: Chạy `assetloom.cmd -SmokeOnly` 2 lượt liên tiếp trên thư mục tạm & cổng tạm (`19770/19780/15173`) để xác nhận bootstrap, tái sử dụng `.venv`/`node_modules`/DB và không tự tải model.
- **Chuẩn UTF-8 trên Windows**:
  - PowerShell 5.1 và Python trên Windows có thể mặc định dùng bảng mã ANSI/OEM cũ nếu không bật chế độ UTF-8.
  - `scripts/assetloom-win.ps1` và CI Windows đặt sẵn `PYTHONUTF8=1` và `PYTHONIOENCODING=utf-8`; toàn bộ manifest JSON được đọc/ghi rõ ràng với `encoding="utf-8"`, còn provenance nhúng trong ảnh PNG dùng chuẩn chunk **`iTXt` (UTF-8)** giúp ký tự tiếng Việt có dấu đi qua vòng lặp xuất–đọc nguyên vẹn trên Windows, macOS và Linux.
- **Prompt mặc định tiếng Anh & dịch tự động cục bộ (`backend/prompt_policy.py`, `backend/prompt_translator.py`)**:
  - Toàn bộ template tích hợp sẵn và prompt/negative prompt mặc định của hệ thống viết bằng tiếng Anh; prompt tiếng Anh của người dùng được giữ nguyên không gọi bộ dịch.
  - Khi cấu hình bộ dịch cục bộ qua `ASSETLOOM_TRANSLATOR_URL` (chỉ chấp nhận loopback `127.0.0.1`/`localhost`/`::1`, hỗ trợ `/translate`, `/v1/chat/completions`, `/api/generate`, không gửi ra ngoài và không tự tải model), prompt không phải tiếng Anh được tự động dịch sang tiếng Anh trước khi gửi tới ComfyUI/Diffusers, bảo vệ tên riêng (ví dụ `Lý Thường Kiệt`) và cú pháp prompt (`<lora:...>`, `embedding:...`, `BREAK`, `(text:1.2)`, `#hex`), đồng thời lưu riêng bản gốc (`prompt_raw`, `negative_prompt_raw`) và bản thực gửi (`prompt_sent`, `negative_prompt`).
  - **Fail-open & chống dịch kép khi replay**: nếu chưa cấu hình bộ dịch, gặp timeout hoặc lỗi, hệ thống gửi nguyên văn bản gốc và không chặn job; luồng replay giữ nguyên metadata PNG/JSON/export cũ và không dịch lại lần hai đối với prompt đã có bản dịch thực gửi.

## Tài liệu tham chiếu

- Đặc tả kỹ thuật: [`docs/SPEC_V3.md`](docs/SPEC_V3.md)
- Chính sách mã nguồn bên thứ ba & license: [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)
- Cổng sản xuất & báo cáo QA dự án SVHK: [`docs/SVHK_EXPORT_GATE.md`](docs/SVHK_EXPORT_GATE.md), [`docs/SVHK_PILOT_BATCH_3.md`](docs/SVHK_PILOT_BATCH_3.md), [`docs/VN029_SCALE_QA.md`](docs/VN029_SCALE_QA.md)
