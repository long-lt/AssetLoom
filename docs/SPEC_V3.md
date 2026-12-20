# Đặc tả Kỹ thuật AssetLoom v3

> Quy tắc ưu tiên: Các quyết định trong `.local-reference/decisions.md` (D1–D4) có độ ưu tiên cao hơn `.local-reference/spec-v2.md`. Repo mới **AssetLoom** độc lập; không sửa CharacterStudio hay mã nguồn trò chơi.

## 1. Production Profile theo dự án
- Công cụ không khóa cứng số nhân vật (không khóa `166`), không khóa cứng thể loại hay phong cách.
- Mỗi `Project` khai báo một **Production Profile**: `style_guide` (có phiên bản), góc nhìn & số hướng, danh sách loại asset bật, `ActionTemplate` (phương pháp AI từng khung hoặc code transform), kích thước ô đích, `fps`, `target_engine` (Godot 4, cocos2d-x, Unity), số nhân vật dự kiến và trần giờ GPU / giờ duyệt tay.
- Mô hình chi phí/thời gian roster (mục 3.5 cũ) trở thành **máy tính kế hoạch** động trong công cụ theo tham số dự án; preset gacha chỉ là mẫu khởi tạo tùy chọn.

## 2. Luồng Pilot & Yêu cầu Kiểm thử được
Luồng chuẩn cho một nhân vật trong Pilot:
1. **Prompt → Mẫu chuẩn (`Character Master`)**: nhập prompt (hiển thị bản gốc và bản gửi đi), sinh ứng viên ở trạng thái `draft`, duyệt tay để khóa thành `approved` (`master_rev`).
2. **Sửa vùng có mask (`inpaint`)**: vẽ mask + `feather_px`; yêu cầu kiểm thử: mọi pixel nằm ngoài vùng `mask + feather_px` phải giữ nguyên tuyệt đối so với ảnh gốc.
3. **Tạo pose (`reference_generate` / `edit_instruct`)**: luôn lấy cùng `Character Master` đã duyệt làm nguồn sự thật; khung liền kề trước đó chỉ là tham khảo bổ sung (không thay thế master).
4. **QA & Export**: chấm chẩn đoán tự động (embedding, khoảng cách bảng màu ngoài mask, IoU hình bóng sau căn neo) + duyệt bằng mắt; chỉ xuất bản `approved` ra sprite **PNG RGBA** kèm **manifest JSON** chứa `pivot` (điểm neo) và `file_hash` (SHA-256).

## 3. Truy vết & Quản lý Trạng thái
- Mọi `AssetVersion` bất biến, lưu đủ: `prompt_raw`, `prompt_sent`, `seed`, `provider`, `model`, `master_rev`, `parent_version_id`, `file_hash`.
- Tách bạch trạng thái `draft` (nháp) và `approved` (đã duyệt). Chỉ bản `approved` mới được khóa làm `Character Master`, dùng cho skin/pose chính thức hoặc đưa vào export.
- **Mock vs Ảnh thật**: bộ kiểm thử tích hợp dùng provider mock (ảnh cố định, lỗi mô phỏng) để kiểm luồng/API/manifest, tách biệt hoàn toàn với ảnh thật. Tuyệt đối không suy diễn hay claim chất lượng hình ảnh, độ giữ nhân vật hay hiệu năng GPU từ kết quả mock.

## 4. Điều kiện Qua Pilot (Phase 0)
- Thử nghiệm bắt buộc trên **3 phong cách (D4)**: (a) cartoon cel-shading viền dày; (b) vẽ tay painterly viền mảnh, bóng mềm; (c) chibi tỉ lệ 2–3 đầu.
- Đánh giá giữ nhận diện nhân vật **sau khi thu nhỏ về kích thước ô đích thật** trên mobile (mặc định tạm 256 px, xác nhận bằng mắt trong biên bản G0).
- Ghi nhận **chi phí thực tế** (hoặc hạn mức miễn phí) và **độ trễ đo thực** (giây/ảnh, VRAM) cho từng model/provider; không điền hay ép số liệu giả.
- Chỉ sang Phase 1 khi mỗi phong cách có ít nhất một chuỗi ảnh thật đầu-cuối được duyệt ở kích thước đích: nhận ra đúng nhân vật qua tư thế, giữ đạo cụ/màu nhận diện và ngoài vùng mask không đổi; ghi rõ các ca rớt, số lần tạo lại và giờ thực. Chủ dự án chốt trần tài nguyên trước benchmark; thiếu bằng chứng hoặc vượt trần thì chưa qua cổng và phải ghi rõ phần cần sửa.

## 5. Kiến trúc, Công nghệ & Fallback
- **Frontend (D2)**: giữ React, TypeScript, Vite, Tailwind, shadcn/ui, Zustand, TanStack Query, Konva, SSE (chỉ đọc frontend InvokeAI để học ý tưởng, không kéo Chakra/socket.io).
- **Backend & Storage**: FastAPI, Pydantic, SQLModel/SQLite (WAL), lưu blob theo SHA-256; chạy trên máy điều khiển (Mac/local). Proof local tối giản ở bước dựng khung có thể dùng mock provider.
- **GPU Worker (D1)**: tách thành provider độc lập chạy Python, PyTorch, `diffusers` trên PC RTX 3060 12 GB (giao tiếp HTTP với app); hậu kỳ/chấm điểm chạy CPU để không tranh VRAM.
- **Mã nguồn InvokeAI (D1 — mức B)**: không cài, không fork InvokeAI. Chỉ chép có chọn lọc các mảnh độc lập (hàng đợi, style preset, hàm xử lý mask/ảnh thuần) sau khi kiểm `LICENSE`/`NOTICE` từng file và ghi nguồn theo commit SHA (xem `docs/THIRD_PARTY.md`). Hiện **chưa có mã upstream nào được chép**.
- **Fallback có bằng chứng**: giữ Diffusers mặc định. Benchmark T4 là tên bài thử, không phải loại GPU; so với ComfyUI trên cùng GPU, model/precision, độ phân giải và workload; ghi riêng thời gian nạp nguội và chạy nóng. Chỉ xem xét ComfyUI nếu Diffusers chậm hơn quá 2 lần hoặc không nạp được model cần. Chạy ở nơi khác hoặc tốn phí chỉ khi chủ dự án duyệt. Không tự fork engine.

## 6. Pháp lý & Phân tách License
- Phân biệt rõ **license model** (trọng số/điều khoản API thương mại, kiểm riêng và lưu trong cấu hình từng model) với **license code** (thư viện và mã tham chiếu).
- Không tự cấp hoặc tự áp đặt license cho mã nguồn AssetLoom của chủ dự án.

## 7. Phạm vi Các Phase
- **Phase 0 (Pilot)**: Dựng khung kiểm thử, đo T4 (`diffusers` trên RTX 3060 12 GB) và T1–T8 trên 3 phong cách D4, chốt model mặc định & biên bản G0. **Không mở rộng sang 166 nhân vật.**
- **Phase 1 (MVP)**: Project/Production Profile, Style Guide, tạo ảnh, sửa vùng và đổi pose theo mẫu ở mức tối thiểu, duyệt (`draft`/`approved`), GPU worker, hàng đợi job/SSE, export PNG RGBA + manifest. Provider online là tùy chọn, không phải điều kiện dùng local.
- **Phase 2**: Canvas tương tác cho mask/feather và so sánh phiên bản; mở rộng edit đã chạy được trong MVP.
- **Phase 3**: Character Bible, turnaround, mask vùng, đổi màu bằng code, QA tự động, hàng đợi duyệt.
- **Phase 4–6**: Animation (AI từng khung + code transform xuất tham số engine), hiệu ứng skill, UI 9-slice, đóng gói & hoàn thiện.
