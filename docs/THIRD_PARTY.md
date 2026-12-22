# Ghi nhận Mã nguồn, Phụ thuộc & License Bên thứ ba (THIRD_PARTY)

## 1. Giấy phép dự án AssetLoom (Project License)

- **Trạng thái hiện tại**: **Owner decision pending** (chủ dự án chưa quyết định / chưa áp đặt license cho mã nguồn AssetLoom).
- Repo **không** tự tạo tệp `LICENSE` và tài liệu này **không tự cấp license** cho mã nguồn AssetLoom theo quy định tại `docs/SPEC_V3.md` §6.

## 2. Chính sách Mã nguồn Upstream & Engine

- **Chính sách InvokeAI**: Không cài đặt và không fork toàn bộ InvokeAI. Chỉ được chép có chọn lọc (mức B) các mảnh độc lập sau khi kiểm tra trực tiếp `LICENSE` và `NOTICE` của từng tệp nguồn. Hiện **chưa có mã upstream nào được chép** vào repo AssetLoom; mọi khảo sát InvokeAI API là tách biệt và không cài đặt/triển khai trong bản này.
- **Quy ước ghi nguồn**: Mọi tệp chép hoặc chỉnh sửa từ upstream phải ghi rõ URL repo, commit SHA (nguồn tham chiếu hiện tại: InvokeAI commit `efebbd8`), tên giấy phép, và ghi chú đã sửa đổi ở đầu tệp.
- **Backend sinh ảnh cục bộ mặc định**: Giữ nguyên **ComfyUI** (khi đã cài cục bộ) / **Diffusers** theo cấu hình hiện hành, không tự tải trọng số model.

## 3. Nguồn License Phụ thuộc Mã nguồn (Code Dependencies)

### 3.1. Backend Python (`requirements.txt`)

`requirements.txt` khóa phiên bản xác định (`==`) cho toàn bộ ngăn xếp lõi CPU đa nền tảng (Windows / macOS / Linux, Python 3.12+), bao gồm cả các phụ thuộc trực tiếp bên dưới và các phụ thuộc gián tiếp cần thiết để đảm bảo môi trường cài đặt lặp lại nhất quán. Ngăn xếp GPU tùy chọn được tách riêng ở mục 3.3.

| Thư viện | License | Nguồn chính thức |
| :--- | :--- | :--- |
| `fastapi` | MIT | https://github.com/fastapi/fastapi |
| `uvicorn` | BSD-3-Clause | https://github.com/encode/uvicorn |
| `pydantic` | MIT | https://github.com/pydantic/pydantic |
| `pillow` | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| `numpy` | BSD-3-Clause | https://github.com/numpy/numpy |
| `httpx` | BSD-3-Clause | https://github.com/encode/httpx |

### 3.2. Frontend Studio (`frontend/package.json`)

| Thư viện | License | Nguồn chính thức |
| :--- | :--- | :--- |
| `react`, `react-dom` | MIT | https://github.com/facebook/react |
| `konva` | MIT | https://github.com/konvajs/konva |
| `react-konva` | MIT | https://github.com/konvajs/react-konva |
| `zustand` | MIT | https://github.com/pmndrs/zustand |
| `vite`, `@vitejs/plugin-react` | MIT | https://github.com/vitejs/vite |
| `tailwindcss`, `@tailwindcss/vite` | MIT | https://github.com/tailwindlabs/tailwindcss |
| `typescript` | Apache-2.0 | https://github.com/microsoft/TypeScript |

### 3.3. Ngăn xếp GPU / Pilot tùy chọn (không bắt buộc cho CPU core)

| Thành phần | License | Nguồn chính thức |
| :--- | :--- | :--- |
| `torch` (PyTorch) | BSD-3-Clause | https://github.com/pytorch/pytorch |
| `diffusers`, `transformers`, `accelerate` | Apache-2.0 | https://github.com/huggingface/diffusers |
| `scipy` (chỉ dùng trong `workers/pilots/`) | BSD-3-Clause | https://github.com/scipy/scipy |
| `ComfyUI` (dịch vụ cục bộ bên ngoài, không đóng gói kèm repo) | GPL-3.0 | https://github.com/comfyanonymous/ComfyUI |

## 4. Nguồn License Trọng số Model AI (Model Weights — tách biệt với License Code)

Mỗi trọng số model phải được kiểm tra điều khoản thương mại độc lập trước khi chốt cấu hình mặc định của dự án:

| Model ID | License trọng số | Nguồn / Model Card |
| :--- | :--- | :--- |
| `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | CreativeML Open RAIL-M | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 |
| `black-forest-labs/FLUX.1-schnell` | Apache-2.0 | https://huggingface.co/black-forest-labs/FLUX.1-schnell |
