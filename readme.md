# HT2 - So sánh OpenCLIP và SigLIP 2 cho tìm ảnh bằng câu mô tả

## Thành viên

- Lê Văn Thanh Mạnh

## Mô tả đề tài

Xây dựng hệ thống tìm kiếm ảnh bằng câu mô tả tiếng Anh trên bộ dữ liệu gồm 50 ảnh chó/mèo lấy từ COCO val2017.

Đồ án so sánh hai phương pháp ngữ nghĩa:

- **OpenCLIP:** `laion/CLIP-ViT-B-16-laion2B-s34B-b88K`
- **SigLIP 2:** `google/siglip2-base-patch16-224`

Mỗi mô hình mã hóa ảnh và truy vấn thành embedding. Ảnh được xếp hạng theo độ tương đồng cosine với truy vấn. Bài làm sử dụng 10 truy vấn và đánh giá bằng:

```text
Hit@5 = số truy vấn có ít nhất một ảnh phù hợp trong 5 kết quả đầu / 10 truy vấn
```

## File chính

- `HT2_CLIP_SigLIP2_Image_Retrieval.ipynb`: notebook chạy toàn bộ thí nghiệm trên Kaggle.
- `metadata_and_sources.csv`: thông tin ảnh, URL nguồn và license.
- `queries_and_ground_truth.csv`: 10 truy vấn và danh sách ảnh phù hợp do người đánh giá gán.
- `top5_results.csv`: 5 kết quả đầu của từng mô hình cho từng truy vấn.
- `hit_at_5_summary.csv`: tổng hợp Hit@5.
- `methodology.json`: cấu hình mô hình, dữ liệu và thiết bị.

## Chạy notebook trên Kaggle

### 1. Tải notebook

1. Đăng nhập Kaggle.
2. Chọn **Create > New Notebook**.
3. Chọn **File > Upload Notebook**.
4. Tải lên file `HT2_CLIP_SigLIP2_Image_Retrieval.ipynb` trong thư mục `image_retrieval`.

### 2. Bật GPU và Internet

Trong phần **Settings** ở thanh bên phải notebook:

- Bật **Accelerator: GPU**.
- Bật **Internet: On**.

GPU giúp chạy embedding nhanh hơn, nhưng notebook có thể chạy bằng CPU nếu cần. Internet cần thiết để clone repository, tải checkpoint Hugging Face và tải dữ liệu COCO.

### 3. Chạy notebook

Notebook có hai repository:

- Notebook clone `https://github.com/thanhmanh-contact/siglip2-clip.git` vào `/kaggle/working/siglip2-clip`.
- Notebook tự tải hoặc sử dụng bộ 50 ảnh trong phiên Kaggle.

Chạy lần lượt các cell theo thứ tự từ trên xuống dưới.

**Lưu ý quan trọng:** Sau khi chạy đến phần contact sheet, xem 50 ảnh rồi tự gán `relevant_ids` trong cell cấu hình `RELEVANT_IDS`. Đây là ground truth do người đánh giá xác nhận thủ công; không lấy kết quả mô hình để tạo ground truth.

Vị trí cần sửa trong notebook:

```python
RELEVANT_IDS = {
    "Q01": ["img04"],
    "Q02": ["img02"],
    # Thêm/sửa ID ảnh phù hợp cho 10 truy vấn
}
```

Sau khi gán đủ 10 truy vấn, chạy tiếp phần kiểm tra dữ liệu và phần so sánh mô hình. Notebook mặc định tải 25 ảnh chó và 25 ảnh mèo, nhưng chỉ 50 ảnh thực sự thuộc bộ dữ liệu sau khi duyệt.

### 4. Dùng bộ ảnh riêng

Nếu muốn thay bộ ảnh COCO bằng bộ ảnh do nhóm thu thập:

1. Tạo Kaggle **Dataset** từ bộ 50 ảnh.
2. Trong notebook, chọn **Add Input** để gắn Dataset.
3. Đổi cấu hình:

```python
DATA_DIR = None
```

thành đường dẫn Dataset trên Kaggle, ví dụ:

```python
DATA_DIR = "/kaggle/input/ten-dataset"
```

Dataset phải có cấu trúc phù hợp:

```text
ten-dataset/
├── metadata.csv
└── images/
    ├── img01.jpg
    ├── img02.jpg
    └── ...
```

Hoặc:

```text
ten-dataset/
├── metadata.csv
├── img01.jpg
├── img02.jpg
└── ...
```

`metadata.csv` cần đúng 50 dòng và có các cột:

```text
image_id,filename,source
```

Cột `object_labels` là tùy chọn. `source` phải ghi URL hoặc nguồn có thể kiểm chứng. Sau đó cập nhật `RELEVANT_IDS` cho các truy vấn của bộ ảnh mới.

### 5. Xem kết quả

Notebook hiển thị:

- 50 ảnh dưới dạng contact sheet.
- 10 truy vấn.
- Top-5 kết quả của OpenCLIP.
- Top-5 kết quả của SigLIP 2.
- Bảng Hit@5.
- Một trường hợp truy vấn để phân tích kết quả khác nhau hoặc kết quả chưa tốt.

Các file kết quả được lưu trong:

```text
/kaggle/working/ht2_submission/
```

Các file gồm:

```text
top5_results.csv
hit_at_5_summary.csv
metadata_and_sources.csv
queries_and_ground_truth.csv
methodology.json
```

Tải về bằng Kaggle **Output** hoặc dùng nút tải file trong Notebook.

### 6. Chạy demo Gradio

Chạy cell cuối cùng có tiêu đề **Demo tìm ảnh bằng Gradio**. Giao diện cho phép:

- Nhập mô tả ảnh bằng tiếng Anh.
- Chọn số ảnh hiển thị.
- Xem kết quả của OpenCLIP và SigLIP 2 cạnh nhau.

Ví dụ truy vấn:

```text
a dog jumping on green grass
a cat wearing a hat
a dog sitting inside a car
```

Notebook gọi `retrieval_demo.launch(share=True)` nên sẽ tạo link Gradio tạm thời để demo.

## Yêu cầu nộp bài

Tệp ZIP cần gồm:

- Notebook `HT2_CLIP_SigLIP2_Image_Retrieval.ipynb`.
- File `readme.md` này.
- 50 ảnh và thông tin nguồn/license.
- Bảng 10 truy vấn, ảnh phù hợp, Top-5 của hai phương pháp và nhận xét ngắn.
- Video báo cáo khoảng 5 phút.

Trong video cần trình bày:

1. Bài toán và cách thu thập 50 ảnh.
2. Cách tìm và xếp hạng của OpenCLIP và SigLIP 2.
3. Demo truy vấn thực tế.
4. Kết quả Hit@5.
5. Một trường hợp hai phương pháp cho kết quả khác nhau hoặc hệ thống tìm chưa đúng.

Do lịch báo cáo trực tiếp bị thay đổi, video thay cho buổi trình bày. Hạn nộp là **23:59 thứ Bảy, ngày 12/12/2026** trên Courses. Cần kiểm tra âm thanh và quyền xem video trước khi nộp.
