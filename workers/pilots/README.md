# Pilot & Project-Specific Batch Scripts (`workers/pilots/`)

Thư mục này chứa các script thử nghiệm một lần và bộ đóng gói lô chuyên biệt cho dự án pilot **Sử Việt: Hào Kiệt (SVHK)** và bài thử **Mountain Courier**, được tách riêng khỏi service cốt lõi (`workers/gpu_worker.py` và `workers/benchmark_d4_pilot.py`).

## Lưu ý dependency tùy chọn

Các script trong thư mục này không bắt buộc cho AssetLoom Studio core (`requirements.txt`), nhưng nếu chạy trực tiếp cần cài thêm tùy theo tác vụ:

- `build_svhk_hero_pilot.py`, `build_vn029_pilot.py`, `svhk_bulk_pilot.py`, `run_svhk_cohort.py`, `stage_svhk_bulk_test.py`: yêu cầu `scipy` (`scipy.ndimage` cho chroma-key pilot).
- `render_svhk_pilot_compare.py`: yêu cầu `ffmpeg` trong `PATH` để xuất video đối chiếu MP4.
- `sdxl_pilot.py`, `courier_pose_pilot.py`, `courier_cutout_qa.py`: yêu cầu môi trường GPU CUDA (`torch`, `diffusers`, `rembg`).
