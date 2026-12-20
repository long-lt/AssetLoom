# Pilot 3 tướng · SVHK Mẫu 2D
VN-002 Trưng Trắc, VN-029 Lý Thường Kiệt, VN-061 Nguyễn Trãi. Hai hồ sơ mới được tạo từ ảnh nhận diện trong đợt 2D và sheet pose nguồn, tranh thẻ riêng. VN-029 giữ nguyên đầu ra đã giao. Không chuyển trạng thái phê duyệt trong thời gian tạo pilot.

- **Gói kỹ thuật:** 3 portrait, 3 tranh thẻ, 3 atlas, 114 ô khung 320×320 RGBA, 18 clip, 6 VFX kích hoạt; y=299 là pixel chân cuối, pivot (160,300). Gói ZIP kiểm 18 hash manifest.
- **Bản đóng gói Mac:** kiểm thực tế BD-05 6v6 trong bản sao game có thử nạp atlas theo màn hình. Không fallback cho ba tướng; từng clip tiến frame; từng VFX active/ultimate tạo đúng một node qua BattleScreen. Ảnh chụp từ PCK. Trace texture Mac Compatibility tại hai điểm lấy mẫu là 162,6 MiB khi vào trận, 358,6 MiB sau khi kích hoạt các kỹ năng. Không phải peak hoặc số liệu Android/iOS. Một lượt chạy headless có cảnh báo tài nguyên khi thoát.
- **Chưa đạt điều kiện phát hành:** cần duyệt độ mượt chuyển pose/đạo cụ, hình ảnh và tải trên điện thoại thật. Động tác thắng và thi triển đang dùng chung pose ra hiệu ở các tướng thử; không tính là kho chuyển động đã duyệt cho sản xuất hàng loạt.
- Không sửa game chính, không đồng bộ master CharacterStudio, không bật lại Kaggle. Tệp giao trong `exports/SVHK-Pilot-3-QA/`; PCK là bản thử cục bộ. Để thử lô 10/166 cần cổng mobile và quyết định duyệt riêng theo trạng thái dự án.
