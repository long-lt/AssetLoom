# VN-029 · Kiểm tra nhập gói và bộ nhớ trên Mac

## Nhập lại đúng file đã giao
- ZIP `VN-029-Godot-QA.zip`, SHA-256 `d60ebb1dad9756a34ff373d7b72375471fdfb05af2921491b5da3767dd270840`.
- Bản sao từ worktree game 6v6 trên Mac, HEAD `e698e201de61193919df48645cd4a1edb1dd982e` (có thay đổi local; HEAD GitHub không đồng nhất với worktree). Bản sao ban đầu không có runtime hoặc manifest VN-029. Không sửa game chính.
- Giải nén các đường dẫn VN-029 từ ZIP, đối SHA-256 từng asset, tạo lại registry, import và xuất PCK. Bản PCK chạy độc lập: BD-05 6v6, không fallback VN-029, sáu clip tiến khung, hai VFX đúng một lần. Test headless báo giữ tài nguyên khi thoát; không đánh dấu là QA phát hành.

## Đo vòng đời atlas
Mac Apple M3, Godot 4.7.2, renderer Compatibility, cửa sổ 360×640. Dùng 12 bản PNG khác đường dẫn và khác byte, xác nhận 12 RID khác nhau trong đường cũ. Card dùng chung để chỉ tạo áp lực từ atlas; không đại diện đầy đủ cho card/VFX của 12 tướng thật. Battlefield có sáu đồng minh và sáu địch sẵn có; không phải đo 12 atlas mới độc lập cùng diễn hoạt trên điện thoại.

| Bước | Hiện trạng Mac (MiB texture theo renderer) | Sửa thử (MiB) |
|---|---:|---:|
| Sảnh trước test | 63.8 | 63.8 |
| Danh sách | 302.5, giữ 12 atlas | 52.5, không nạp atlas |
| Trận 6v6 sau khi mở danh sách | 328.7, giữ 12 | 203.7, sáu atlas đồng minh |
| Về sảnh | 329.4, giữ 12 | 100.2, chỉ atlas của tướng đang hiển thị |

Nguyên nhân: `VietUI.figure(cid, true)` vẫn gọi `AssetHelper.load_texture` cho atlas trước khi đổi sang tranh thẻ; autoload giữ tham chiếu đến khi thoát game. Bản sửa thử ưu tiên tranh thẻ khi chỉ cần chân dung và không pin atlas trận bằng autoload. Sau khi mở/đóng danh sách lần nữa, số atlas trở lại như trước; VN-029 và bài tích hợp Godot chính đều pass. Thay đổi chỉ ở bản sao QA. Không suy diễn FPS, VRAM đỉnh hay khả năng chạy Android/iOS từ số liệu trên Mac.

Atlas hiện tại 2560×1600, import lossless không mipmap; 12 texture tương đương RGBA8 khoảng 187.5 MiB theo byte hình học, gồm ô trống cuối atlas, chưa tính các texture khác hay phần cấp phát của driver. Kiểm tiếp trên một máy điện thoại thật (đo 12 texture độc lập, cold/warm roster, sảnh, vào/ra trận, frame-time và texture/RSS); duyệt chuyển động, đạo cụ và hình ảnh riêng trước lô 166.
