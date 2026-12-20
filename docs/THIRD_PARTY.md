# Ghi nhận Mã nguồn & Thành phần Bên thứ ba (THIRD_PARTY)

- **Chính sách InvokeAI**: Không cài đặt và không fork toàn bộ InvokeAI. Chỉ được chép có chọn lọc (mức B) các mảnh độc lập sau khi kiểm tra trực tiếp `LICENSE` và `NOTICE` của từng tệp nguồn.
- **Quy ước ghi nguồn**: Mọi tệp chép hoặc chỉnh sửa từ upstream phải ghi rõ URL repo, commit SHA (nguồn tham chiếu hiện tại: InvokeAI commit `efebbd8`), tên giấy phép, và ghi chú đã sửa đổi ở đầu tệp.
- **Trạng thái hiện tại**: **Chưa có mã upstream nào được chép** vào repo AssetLoom.
- **Phân biệt license**:
  - *License code*: Áp dụng cho thư viện và mã nguồn bên thứ ba (ví dụ Apache 2.0, MIT); tuân thủ điều kiện ghi công và `NOTICE` khi có chép mã.
  - *License model*: Áp dụng riêng cho trọng số model AI và điều khoản dịch vụ API (kiểm tra quyền thương mại độc lập với license code trước khi đưa vào cấu hình mặc định).
- **Mã nguồn AssetLoom**: Toàn bộ mã nguồn mới của AssetLoom thuộc chủ dự án; tài liệu này **không tự cấp license** cho mã nguồn AssetLoom.
