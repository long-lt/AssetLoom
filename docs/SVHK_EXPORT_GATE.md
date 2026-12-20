# Cổng sản xuất 166 tướng · Sử Việt: Hào Kiệt

**Phạm vi:** 166 VN-ID chính, hướng mỹ thuật `SVHK_2D_MOBILE_V1`. Pilot người đưa thư kiểm tra GPU và alpha, không phải tướng trong roster. Không tính ảnh nháp, ảnh đứng, bộ chuyển động mẫu cũ chưa duyệt hoặc đường dẫn placeholder là một tướng hoàn tất.

## Điều kiện mở lô

1. Làm xuyên suốt một mã thật: **VN-029 · Lý Thường Kiệt**. Dùng hồ sơ/trang bị đã chốt; phải đọc được mặt, mảng màu và ấn/kiếm khi chuyển động. Kiểm lại ở 100 và 150 px trên nền trận, không chỉ nền trơn.
2. Một gói đủ gồm concept A/B/C/D (trừ ngoại lệ ghi rõ), mẫu nguồn, portrait, tranh thẻ, tranh chi tiết/avatar theo đặc tả, battle sprite và 6 clip `idle/attack/skill/hit/victory/death`. VFX gắn đúng skill, tách khỏi sprite. Khung atlas RGBA 320×320; pivot (160, 300), không kéo méo, không ảnh cố định lặp giả chuyển động. Frame map ghi FPS, loop, thứ tự khung và mốc tác động; kiểm tra hành vi ở runtime.
3. Kiểm chứng bằng Godot 6v6 trên bản thử riêng: không dùng fallback, chạy đủ 6 clip, đúng đường chân, đòn/VFX không phát lặp; kiểm lại bản đã đóng gói và màn hình điện thoại. Giữ dấu vết file gốc, hash, phiên bản và kết quả QA. Chỉ ký duyệt pilot trên asset thật.
4. Sau khi pilot đạt, mở lô 10 tướng với mẫu dáng khác nhau (Văn/Võ, tướng cưỡi và dáng dài); không đổi thiết lập giữa lô nếu chưa ghi phiên bản. Sau đó tiếp tục đến 166. Báo QA theo mốc 10, kèm danh sách VN-ID; giữ một lượt duyệt cuối. Không tự đưa bản nháp vào game.

## Các trạng thái không được gộp

- **Nháp:** có file đầu ra, chưa nghiệm thu.
- **Đủ bộ/QA đạt:** đủ asset và kiểm runtime, đang chờ duyệt.
- **Đã duyệt:** bộ ảnh được duyệt, hash khớp, cho phép tạo gói xuất.
- **Sẵn sàng cho game:** export có registry từ manifest, build tải đúng pack và qua đối soát. Không chỉnh registry bằng tay.

Bản game gốc và bản xuất cũ giữ nguyên trong khi thử. Không mở lại job Kaggle cũ, không cài InvokeAI, không thay asset chính trước duyệt.
