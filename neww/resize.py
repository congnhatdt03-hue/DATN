import cv2
import numpy as np

# ==========================
# 1. Đọc ảnh đầu vào
# ==========================

image_path = "neww/image_box_2409_2818_20250423_105234_png.rf.1e0bff4c0fe0f4adb61c3a453049cd1b.jpg"   # Đổi tên file ảnh của bạn ở đây
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError("Không đọc được ảnh. Hãy kiểm tra lại đường dẫn ảnh.")

h, w = img.shape[:2]
print("Kích thước ảnh gốc:", w, "x", h)

# ==========================
# 2. Kích thước đầu ra mong muốn
# Ví dụ: đưa ảnh về tỉ lệ 4:3
# Giữ chiều cao 580 thì chiều ngang = 580 * 4 / 3 ≈ 773
# ==========================

target_w = 773
target_h = 580

# ==========================
# 3. Cách 1: Resize ảnh
# ==========================
# Resize sẽ tính lại pixel.
# Nếu target_w / target_h khác tỉ lệ ảnh gốc,
# ảnh có thể bị méo.

resized_img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

cv2.imwrite("output_resize.jpg", resized_img)

print("Đã lưu ảnh resize: output_resize.jpg")
print("Kích thước ảnh resize:", target_w, "x", target_h)

# ==========================
# 4. Cách 2: Padding ảnh
# ==========================
# Padding không kéo ảnh.
# Ảnh gốc được đặt vào giữa khung mới.
# Phần thiếu sẽ được thêm viền màu đen.

# Nếu ảnh gốc lớn hơn khung target, cần thu nhỏ đều trước để vừa khung.
# Nếu ảnh gốc nhỏ hơn khung target, giữ nguyên kích thước và thêm padding.

scale = min(target_w / w, target_h / h)

new_w = int(w * scale)
new_h = int(h * scale)

# Resize đều để ảnh vừa trong khung, không méo tỉ lệ
img_keep_ratio = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

# Tạo khung nền đen kích thước target
padding_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)

# Tính vị trí để đặt ảnh vào giữa khung
x_offset = (target_w - new_w) // 2
y_offset = (target_h - new_h) // 2

# Gắn ảnh vào giữa khung
padding_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_keep_ratio

cv2.imwrite("output_padding.jpg", padding_img)

print("Đã lưu ảnh padding: output_padding.jpg")
print("Kích thước ảnh padding:", target_w, "x", target_h)
print("Kích thước ảnh thật bên trong padding:", new_w, "x", new_h)