# Bài 7 – AI hoạt động như thế nào? Từ hệ chuyên gia đến học máy và học sâu

**Sinh viên thực hiện:** Kiệt (ngành Trí tuệ nhân tạo, Trường ĐH Công nghệ – ĐHQG Hà Nội)

Repo này cài đặt và chạy lại toàn bộ code trong slide *“Buổi 8: AI hoạt động như thế nào? – Từ hệ chuyên gia đến học máy và học sâu”*, dùng thư mục `code/` và `data/` thầy cung cấp. Kèm theo là notebook ghi **câu lệnh và kết quả chạy**, phần hoạt động trên lớp và câu trả lời cho các câu hỏi thảo luận.

- 📓 **Notebook chính:** [`Bai7_notebook.ipynb`](Bai7_notebook.ipynb). Mọi ô đã được chạy sẵn, kết quả hiển thị ngay trên GitHub.
- 📄 **Báo cáo kết quả (PDF):** [`bao_cao/Bao_cao_Bai7.pdf`](bao_cao/Bao_cao_Bai7.pdf)
- 🧾 **Log chạy từng file `.py`:** [`ket_qua/log_chay_code.txt`](ket_qua/log_chay_code.txt)

## Kết quả tóm tắt

- **14/14 file `code/*.py` của thầy chạy không lỗi.** Ngoài ra, 5 đoạn code có trong slide nhưng chưa có file đã được cài thêm vào `code_bo_sung/`: hệ chuyên gia (slide 10), một nơ-ron (45), MLP trên Iris (62), kiểm tra chéo (79) và đánh giá mô hình (81).
- **Đối chiếu tự động với slide:** 19/19 file cho kết quả khớp với kết quả in trên slide (64 dòng kết quả được so). Chi tiết ở mục 7 của notebook và file [`ket_qua/doi_chieu_voi_slide.csv`](ket_qua/doi_chieu_voi_slide.csv).
- **Kiểm chứng độc lập:**
  - hạ gradient cho kết quả trùng nghiệm đóng bình phương tối thiểu;
  - k-NN tự viết dự đoán trùng 100% với scikit-learn;
  - gradient từ lan truyền ngược trùng gradient số (sai lệch khoảng 10⁻¹¹);
  - tích chập NumPy trùng `scipy.signal.correlate2d`;
  - `gen_data.py` sinh lại đúng 3 file dữ liệu.
- **Hoạt động trên lớp (slide 83, Iris):**
  - Trên tập kiểm tra của slide, k-NN đạt 0,978 và MLP đạt 0,956, chỉ chênh nhau **1 mẫu**.
  - Qua 20 lần chia train/test ngẫu nhiên, hai mô hình ngang nhau: trung bình 0,966 so với 0,969, hòa 14/20 lần.
  - Chuẩn hóa dữ liệu làm k-NN *kém đi* trên Iris (0,951).

| File | Slide | Kết quả chính | Khớp slide |
|---|---|---|---|
| `code/01_linreg.py` | 22 | Hệ số [0,88; −0,27], R² = 0,897, RMSE = 0,71 | ✓ |
| `code/02_gradient_descent.py` | 21 | MSE 30,053 → 0,652; w = 0,873, b = 0,915 | ✓ |
| `code/03_logistic.py` | 25 | Accuracy 0,867; P(đậu | 4 giờ) = 0,492 | ✓ |
| `code/04_knn_scratch.py` | 28 | Accuracy (k = 5) = 0,978 | ✓ |
| `code/05_tree.py` | 31–32 | Accuracy 0,933 và cây/luật như slide | ✓ |
| `code/06_kmeans_scratch.py` | 35 | 8 vòng lặp; tâm (29; 73,5), (60,3; 49), (88,3; 24,9); cụm 50/60/40 | ✓ |
| `code/07_qlearning.py` | 39 | Chính sách né bẫy X, tới đích G | ✓ |
| `code/08_perceptron.py` | 47 | AND = OR = 1,00; XOR = 0,50 | ✓ |
| `code/09_forward_backward.py` | 55 | p = 0,542; L = 0,21; dL/dW2 = [−0,147; −0,152] | ✓ |
| `code/10_mlp_scratch.py` | 58 | loss 0,2749 → 0,0006; dự đoán [0,02; 0,98; 0,98; 0,03] | ✓ |
| `code/11_moons.py` | 63 | test: Logistic 0,908 · k-NN 0,950 · Cây 0,908 · MLP 0,942 | ✓ |
| `code/12_digits.py` | 66 | 1797 mẫu, 64 đặc trưng; train 1,0, test 0,976 | ✓ |
| `code/13_conv.py` | 69 | Ảnh 8×8 → bản đồ đặc trưng 6×6 như slide | ✓ |
| `code/14_regularization.py` | 73 | test: 0,850 / 0,858 / 0,800 | ✓ |
| `code_bo_sung/slide10_he_chuyen_gia.py` | 10 | Suy ra nghi_cum rồi nen_nghi_ngoi | ✓ |
| `code_bo_sung/slide45_mot_noron.py` | 45 | z = 0,9; ReLU = 0,9; sigmoid = 0,711 | ✓ |
| `code_bo_sung/slide62_mlp_iris.py` | 62 | MLP accuracy 0,956 | ✓ |
| `code_bo_sung/slide79_kiem_tra_cheo.py` | 79 | Cây 0,960 · k-NN 0,960 · MLP 0,967 | ✓ |
| `code_bo_sung/slide81_danh_gia.py` | 81–82 | Accuracy 0,956 (43/45); 2 virginica → versicolor | ✓ |

## Cấu trúc thư mục

```
├── Bai7_notebook.ipynb      # notebook: câu lệnh + kết quả chạy + giải thích + hình
├── code/                    # 14 file .py của thầy (giữ nguyên)
├── code_bo_sung/            # 5 đoạn code trong slide chưa có file + file hoạt động trên lớp (slide 83)
├── data/                    # iris.csv, diem_thi.csv, khach_hang.csv
├── gen_data.py              # sinh lại dữ liệu (seed cố định), của thầy
├── ket_qua/
│   ├── log_chay_code.txt    # output khi chạy từng file .py
│   ├── doi_chieu_voi_slide.csv
│   └── hinh/                # 15 hình minh họa xuất từ notebook
├── bao_cao/Bao_cao_Bai7.pdf # báo cáo kết quả
├── README_goc.txt           # README gốc kèm theo code của thầy
└── requirements.txt
```

## Cách chạy lại

```bash
pip install -r requirements.txt
python code/01_linreg.py                 # chạy từng file, đứng ở thư mục gốc của repo
python code_bo_sung/slide10_he_chuyen_gia.py
jupyter notebook Bai7_notebook.ipynb     # mở notebook rồi chọn Run All (~1 phút)
```

Môi trường đã chạy: Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2. Theo slide 85, kết quả có thể lệch nhẹ nếu dùng phiên bản thư viện khác.

## Một số hình minh họa

**Ranh giới quyết định của 4 mô hình trên dữ liệu phi tuyến `make_moons` (slide 63–64)**
![moons](ket_qua/hinh/07_moons_ranh_gioi.png)

**Quá khớp và điều chuẩn (slide 71–74)**
![dieu chuan](ket_qua/hinh/11_dieu_chuan.png)

**Hoạt động trên lớp: k-NN và MLP qua 20 lần chia train/test ngẫu nhiên**
![iris](ket_qua/hinh/13_iris_knn_vs_mlp.png)

## Trả lời câu hỏi thảo luận (tóm tắt, chi tiết ở mục 6 của notebook)

1. **Khi nào nên dùng hệ chuyên gia thay vì học máy?** Khi tri thức đã rõ ràng, ổn định và viết được thành luật; khi có ít hoặc không có dữ liệu gán nhãn; khi bắt buộc giải thích được từng kết luận; và khi phạm vi hẹp, hậu quả của sai sót lớn. Không nên dùng khi quy luật khó viết thành luật (ảnh, tiếng nói, ngôn ngữ) hoặc khi tri thức thay đổi liên tục.
2. **Vì sao học sâu cần nhiều dữ liệu và năng lực tính toán?** Vì có rất nhiều tham số: ngay MLP nhỏ trong bài đã có 6.570 tham số, và mạng thực tế có hàng triệu tới hàng tỷ. Ít dữ liệu thì mạng dễ quá khớp. Mạng còn phải tự học đặc trưng từ dữ liệu thô, nên cần nhiều ví dụ đa dạng. Huấn luyện là lặp đi lặp lại các phép nhân ma trận lớn qua nhiều epoch, nên cần GPU/TPU. Cuối cùng, phải thử nhiều siêu tham số, mỗi lần thử là một lần huấn luyện lại.
3. **Khác biệt giữa ba phương pháp:**
   - Hệ chuyên gia dùng luật do người viết, ít cần dữ liệu và dễ giải thích.
   - Học máy học tham số từ dữ liệu có cấu trúc.
   - Học sâu dùng mạng nhiều lớp, tự học đặc trưng từ dữ liệu thô, cần nhiều dữ liệu và khó giải thích.
   - Quan hệ: học sâu ⊂ học máy ⊂ AI.
4. **Kiến trúc mạng nơ-ron (LLO16):**
   - Mạng gồm các nơ-ron, mỗi nơ-ron tính f(w·x + b), xếp thành lớp đầu vào → các lớp ẩn → lớp đầu ra.
   - Hàm kích hoạt phi tuyến là bắt buộc.
   - Mạng được huấn luyện bằng vòng lặp lan truyền tới → tính mất mát → lan truyền ngược → hạ gradient.
