# Sử Việt Hào Kiệt · Nhập và nghiệm thu sprite 2D theo lô

Cập nhật 20/12/2026. Tài liệu vận hành cho bộ làm lại `SVHK_2D_MOBILE_V1`; không thay đặc tả, dữ liệu hay trạng thái duyệt của game chính.

## Đã đối chiếu

- Roster, kỹ năng và chỉ số của bản QA đang dùng khớp byte với ba tệp tương ứng ở game chính (HEAD quan sát `e698e20`): 166 VN-ID, 664 skill ID. Vì vậy ưu tiên nối VFX bằng skill ID; không suy từ tên hiển thị.
- Registry game chính tại thời điểm kiểm có 10 đường dẫn portrait/card/sprite và một đường dẫn VFX. Registry mẫu của bản QA có 13/13/13 và bốn VFX. Đây là số đường dẫn đang khai báo ở hai bản, **không phải** số tướng mới đã nhập hay đủ điều kiện phát hành.
- Danh mục hợp nhất đến mốc 70 đã đối chiếu 70 VN-ID không trùng, 28 ZIP và 560 đường dẫn tài sản. PCK hợp nhất đã kiểm trên Windows ở mốc 30, gồm năm lượt 6v6 trong cùng một pack. Các mốc cao hơn có kiểm PCK riêng theo lô, không gọi là đã chạy toàn bộ trên một pack.
- Gói QA có atlas PNG 320×320 mỗi ô, pivot (160, 300), frame map, sáu clip, portrait, card và dữ liệu VFX. Đây là đầu ra kỹ thuật; bộ hình gốc, độ mượt chuyển động, ngoại lệ cưỡi và nghiệm thu điện thoại cần được duyệt riêng.

## Trình tự bàn giao

1. Từ danh mục tổng, dùng VN-ID để tra ZIP và đối chiếu SHA của ZIP, manifest và tài sản. Trùng đường dẫn không phân biệt hoa thường hoặc trùng VN-ID thì dừng trước khi chép. Bỏ tệp README và receipt khỏi thư mục tài sản runtime.
2. Chép đúng phần `assets/characters/<VN-ID>/` và manifest tương ứng vào **bản sao game**, không giải nén chồng lên game chính. Giữ nguyên bộ cũ để đối chiếu và hoàn tác.
3. Tạo lại registry từ manifest bằng `tools/build_asset_registry.py`; không sửa đường dẫn JSON bằng tay. Bản phát triển đọc được `QC_REQUIRED`; bản release chỉ nhận `APPROVED` hoặc `RELEASE_READY`. Không duyệt kỹ thuật thay duyệt mỹ thuật.
4. Chạy bản Godot đã đóng gói, tải đúng atlas/portrait/card và thử đủ sáu clip. Thử đội hình trộn lô cũ/mới, đối chiếu tên và skill ID hiện hành. Kiểm mốc VFX đúng một lần, pivot/alpha, không fallback và không xén đạo cụ; không suy hiệu năng điện thoại từ headless Windows.
5. Kiểm máy thật với cảnh 6v6. So 100/150 px, đọc mặt và đạo cụ, nối idle/cảnh kỹ năng, độ dễ đọc HUD, thời gian tải, bộ nhớ và giật khung; ghi model điện thoại, bản build và cách đo. Dung lượng 28 file ZIP không phải dung lượng game cài đặt.
6. Cho một lượt duyệt cuối từ đúng phiên bản và hash. Chỉ asset đích đã duyệt mới được đưa vào bản phát hành; chạy lại registry release và thử bản đóng gói sau đó.

## Đường dẫn chuẩn khi gửi tiến độ

Ảnh so sánh và danh mục có thể gửi qua chat. Toàn bộ ZIP từ lô 02 trở đi được giữ ở `Documents\AssetLoom-PC-20261220\exports-pc` trên Shinobi; bản lô 01 đã giao trong chat. Bảng tra cứu nêu rõ tệp có thể tải trong chat so với tệp đã xác minh trên PC. Hạn mức tạo ảnh không ngăn đóng gói/kiểm các bộ đã có đủ nguồn; không lấy ảnh đứng hoặc ảnh thay thế để báo đạt mốc.

## Phép đo trên PC trong lúc chờ tạo ảnh

Xem [vòng đời atlas và tranh thẻ trên Windows](SVHK_WINDOWS_ATLAS_MEMORY_QA.md): atlas đã được giải phóng đúng phạm vi màn hình trong thử nghiệm hai đội hình. Bản thử bỏ lưu tranh thẻ qua autoload giảm mức texture quan sát khi về sảnh từ 166.4 xuống 100.4 MiB, chưa tích hợp hoặc nghiệm thu điện thoại.
