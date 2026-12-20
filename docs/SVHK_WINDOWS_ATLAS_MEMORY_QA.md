# Sử Việt Hào Kiệt · Bộ nhớ atlas và tranh thẻ trên Windows

20/12/2026. Shinobi RTX 3060, Godot Compatibility, cửa sổ 360×640, bản đóng gói độc lập từ bản sao QA. 12 tướng đã giao, hai đội hình đồng minh rời nhau; giữ địch sẵn có của BD-05. Mỗi trận xác minh 6v6 và sáu texture atlas độc lập của đồng minh. Không thay code, save hay asset game chính.

| Cảnh | Atlas nền → thử | Tranh thẻ trong bộ nhớ nền → thử | Texture renderer MiB nền → thử |
|---|---:|---:|---:|
| Sảnh ban đầu | 1 → 1 | 1 → 1 | 64.3 → 64.3 |
| Danh sách 12 tướng | 0 → 0 | 12 → 12 | 119.0 → 119.0 |
| Trận A sau danh sách | 6 → 6 | 12 → 4 | 269.9 → 221.9 |
| Về sảnh sau A | 1 → 1 | 12 → 1 | 166.4 → 100.4 |
| Trận B với đội khác | 6 → 6 | 12 → 3 | 269.9 → 215.9 |
| Danh sách sau B | 0 → 0 | 12 → 12 | 153.2 → 153.2 |
| Về sảnh sau B | 1 → 1 | 12 → 1 | 166.4 → 100.4 |

- Bản nền Windows đã không ghim atlas qua `AssetHelper`. Danh sách không nạp atlas; mỗi trận chỉ giữ atlas của sáu đồng minh hiện tại; trở về sảnh chỉ còn atlas nhân vật trưng bày. Không áp lại bản thay đổi atlas cũ.
- Phần còn lại là tranh thẻ độ phân giải cao: cả 12 vẫn được autoload giữ sau khi rời danh sách. Bản thử cho các màn hình giữ tham chiếu tranh thẻ khi sử dụng thay vì ghim qua autoload. Trận vẫn có thể giữ tranh thẻ của tướng hiện tại để vẽ thứ tự lượt/thông tin hành động. Kiểm lại theo đội hiện tại (không bắt buộc số tranh thẻ bằng 0 trong trận).
- Bản thử giảm 66.0 MiB texture sau khi về sảnh tại hai lần đo; không giảm chi phí danh sách khi 12 thẻ cùng hiển thị. Trước khi cân nhắc tích hợp, đo cả việc tải lại danh sách và khựng khung trên điện thoại, cũng như mở kho/triệu hồi/chi tiết tướng. Có thể cần thumbnail riêng cho danh sách khi mở rộng. Quan sát là bộ nhớ texture báo bởi renderer tại điểm lấy mẫu, không phải VRAM hoặc RSS đỉnh, FPS hay nghiệm thu di động.
- Receipt nền: `SVHK-Windows-Atlas-QA-receipt.json`, PCK SHA `afb5f43ee7f2f02a80f2af71ada4d04f952d83adcfde9f746c16e7a7ea0a89bc`. Receipt bản thử: `SVHK-Windows-Atlas-Card-Candidate-V2-QA-receipt.json`, SHA `3da2250cba776ed71ea7ec00981382626bf48ec118b0bf3bb0282cd2ce3d3add`. Hai receipt giữ trong thư mục QA exports. Không tự nâng trạng thái duyệt hoặc đưa bản thử vào runner lô.
