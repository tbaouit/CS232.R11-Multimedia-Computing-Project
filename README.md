# CS232 - Robust Text-in-Image Watermarking (LSB vs. DWT-DCT)

Đồ án môn **Tính toán Đa phương tiện (CS232)**: Nghiên cứu, cài đặt thuần thuật toán CPU và đánh giá thực nghiệm kỹ thuật thủy vân văn bản tiếng Việt (UTF-8) trong ảnh số, so sánh hai miền kinh điển:
- **Spatial Domain (`algorithms/lsb.py`)**: Nhúng trực tiếp vào `1, 2, 3` bit ít quan trọng nhất (LSB) trên 3 kênh `B, G, R` bằng phép toán bit NumPy vectorized.
- **Frequency Domain (`algorithms/dwt_dct.py`)**: Kết hợp biến đổi sóng nhỏ rời rạc **1-level Haar DWT** và **8x8 DCT** trên kênh độ sáng `Y` (`YCrCb`), điều chỉnh cặp hệ số trung tần `(4, 3)` & `(3, 4)` với cơ chế bảo vệ biên DC và nhúng lặp phân tán **Majority Voting** (`repeat=3`).

---

## 1. Cấu trúc thư mục

```text
├── requirements.txt
├── data/
│   └── kodak24/            # Bộ 24 ảnh chuẩn Kodak (PNG không nén mất dữ liệu)
├── common/
│   ├── __init__.py
│   ├── utils.py            # Mã hóa UTF-8 <-> bits (16-bit header), PSNR, SSIM, BER, BPP, Difference Map
│   └── attacks.py          # 7 nhóm tấn công giả lập (15 mức độ) với seed cố định
├── algorithms/
│   ├── __init__.py
│   ├── lsb.py              # Spatial Domain: LSB (1, 2, 3-bit)
│   └── dwt_dct.py          # Frequency Domain: 1-level Haar DWT + 8x8 DCT + Majority Voting
├── results/                # Thư mục tự động xuất bảng CSV và biểu đồ sau khi chạy benchmark.py
├── benchmark.py            # Chạy 3 kịch bản thực nghiệm trên toàn bộ Kodak24
└── app.py                  # Giao diện Demo trực quan 2 Tab bằng Gradio
```

---

## 2. Kiến trúc hệ thống đơn giản (Modular Architecture)

Hệ thống được thiết kế theo kiểu **hàm thuần (functional, không OOP rườm rà)** chia thành **3 tầng độc lập**, giúp dễ đọc, dễ bảo trì và có thể thay thế thuật toán mà không cần sửa code đánh giá hay giao diện:

```text
                       ┌───────────────────┐
  Ảnh gốc (BGR) ──────►│                   │
                       │  algorithms/      │───► Ảnh sau nhúng (Watermarked)
  Chuỗi UTF-8 ────────►│  embed()          │         │
  (16-bit Header +     └───────────────────┘         ▼
   Payload bits)                            ┌─────────────────────┐
                                            │  common/attacks.py  │
                                            │  apply_attack()     │
                                            └─────────────────────┘
                                                     │
                                                     ▼ Ảnh sau tấn công
                       ┌───────────────────┐         │
  Chuỗi trích xuất ◄───│  algorithms/      │◄────────┘
  + Mảng bit payload   │  extract()        │
                       └───────────────────┘
                                 │
                                 ▼
                       ┌───────────────────┐
                       │  common/utils.py  │───► PSNR, SSIM, BER (%), BPP,
                       │  Metrics & Visual │     Runtime (ms), Difference Map
                       └───────────────────┘
```

### 2.1. Quy ước giao diện thống nhất (Interface Contract)
Cả `algorithms/lsb.py` và `algorithms/dwt_dct.py` đều tuân thủ đúng **3 hàm chuẩn**:
1. `embed(image_bgr, text, **kwargs) -> np.ndarray`: Nhúng chuỗi UTF-8 vào ảnh BGR, kiểm tra sức chứa trước khi nhúng (ném `ValueError` nếu chuỗi vượt quá dung lượng ảnh).
2. `extract(image_bgr, expected_bit_len=None, **kwargs) -> tuple[str, list[int]]`:
   - **Chế độ Blind Extraction (`expected_bit_len=None`)**: Tự đọc 16 bit đầu tiên để suy ra độ dài payload rồi giải mã thành chuỗi tiếng Việt (dùng `errors="replace"` để không bị crash khi có bit lỗi).
   - **Chế độ Đánh giá BER (`expected_bit_len=<int>`)**: Bỏ qua giá trị header, cắt đúng `expected_bit_len` bit sau header để tính tỷ lệ lỗi bit `BER (%)` chính xác ngay cả khi 16-bit header đã bị phá hỏng bởi tấn công nặng.
3. `get_max_capacity_bits(image_bgr, **kwargs) -> int`: Tính tổng số bit tối đa ảnh có thể chứa (bao gồm 16-bit header).

### 2.2. Định dạng gói tin nhúng (Bit Packet)
Mọi chuỗi tiếng Việt đầu vào (mặc định `"UIT-CS232 | Bản quyền Nhóm - 2026"`) được đóng gói thống nhất tại `common/utils.py`:
- **16-bit Header**: Lưu độ dài phần nội dung tính theo bit (hỗ trợ tối đa `65.535` bit). Với chuỗi mặc định: `304` bit (`0000000100110000`).
- **Payload UTF-8**: Các byte UTF-8 của chuỗi văn bản chuyển sang nhị phân 8 bit/byte (`38 byte = 304 bit`).
- **Tổng số bit nhúng**: `16 + 304 = 320 bit`.

### 2.3. Tóm tắt nguyên lý 2 thuật toán
- **Spatial Domain – LSB (`algorithms/lsb.py`)**:
  - Gom mỗi `num_bits` (`1, 2` hoặc `3`) bit thành 1 giá trị nguyên, dùng mặt nạ bit NumPy vectorized xóa `num_bits` bit thấp nhất của các giá trị kênh màu `B, G, R` đầu tiên và ghi đè bằng phép `OR` bit.
  - Rất nhanh (`~1 ms`), chất lượng ảnh gần như tuyệt đối (`PSNR > 80 dB`, `SSIM = 1.0`), dung lượng cực lớn (`3–9 BPP`), nhưng rất mong manh trước mọi phép biến đổi mất dữ liệu.
- **Frequency Domain – DWT-DCT (`algorithms/dwt_dct.py`)**:
  1. Chuyển `BGR → YCrCb (float32)` và chỉ xử lý trên **kênh độ sáng `Y`** (tách biệt với màu sắc `Cr, Cb` vốn bị JPEG nén mạnh).
  2. Tự động `edge-pad` chiều cao/rộng về bội số của `16` để chạy được với mọi kích thước ảnh.
  3. Áp dụng **1 tầng Haar DWT** (`pywt.dwt2`), chọn băng tần xấp xỉ **`LL`** (qua thực nghiệm cho độ bền nén JPEG vượt trội so với `HL`).
  4. Chia băng `LL` thành các khối `8x8`, biến đổi `cv2.dct()` và nhúng 1 bit/khối bằng cách ép chênh lệch đối xứng cặp hệ số trung tần `c1 = (4, 3)` và `c2 = (3, 4)` với cường độ `alpha = 35.0`:
     - Bit `1`: đảm bảo `c1 - c2 >= alpha`
     - Bit `0`: đảm bảo `c2 - c1 >= alpha`
  5. Dịch nhẹ thành phần DC nếu khối `LL` bị bão hòa trắng/đen tuyệt đối (tránh mất sóng AC khi làm tròn về `uint8`), rồi biến đổi ngược `idct` → `idwt2` → cắt lại kích thước gốc → `YCrCb → BGR`.
  6. **Nhúng lặp phân tán & Majority Voting (`repeat = 3`)**: Mỗi bit được nhúng lặp 3 lần ở 3 phân vùng tách biệt (trên, giữa, dưới ảnh). Khi trích xuất, kiểm tra `c1 > c2` trên cả 3 bản sao và lấy kết quả theo số đông (2/3 phiếu).

---

## 3. Cách đánh giá bằng Attack và Hệ thống chỉ số

### 3.1. Quy trình đánh giá bằng 7 nhóm Attack (`common/attacks.py`)
Tất cả phép tấn công đều gọi thống nhất qua `apply_attack(image_bgr, attack_name)` với `RANDOM_SEED = 42` để đảm bảo kết quả tái lập 100%:

| Nhóm Attack | Các mức thử nghiệm | Bản chất tác động lên ảnh | Ý nghĩa thực tế |
| :--- | :--- | :--- | :--- |
| **1. No Attack** | `No Attack` | Mã hóa/giải mã PNG không tổn hao (giữ nguyên 100% pixel). | Mốc kiểm tra tính đúng đắn cơ bản của thuật toán (`BER` phải bằng `0%`). |
| **2. Nén JPEG** | `JPEG Q=90`, `Q=70`, `Q=50`, `Q=30` | Chuyển `YCrCb`, chia khối `8x8` DCT và lượng tử hóa cắt bỏ tần số cao (`Q` càng nhỏ nén càng nặng). | Ảnh bị nén tự động khi tải lên Facebook, Zalo, Messenger hoặc lưu `.jpg`. |
| **3. Nhiễu Gaussian** | `sigma=5`, `sigma=15` | Cộng nhiễu ngẫu nhiên phân phối chuẩn $\mathcal{N}(0, \sigma^2)$ lên toàn bộ mọi điểm ảnh. | Nhiễu hạt từ cảm biến camera chụp thiếu sáng hoặc nhiễu đường truyền. |
| **4. Nhiễu Muối tiêu** | `Salt & Pepper (1%)`, `(3%)` | Biến ngẫu nhiên 1% hoặc 3% điểm ảnh thành đen (`0`) hoặc trắng (`255`); các pixel còn lại giữ nguyên. | Lỗi bit cục bộ, điểm ảnh chết trên cảm biến. |
| **5. Làm mờ Gaussian** | `Blur (3x3)`, `(5x5)` | Lọc thông thấp tích chập làm trung bình hóa các pixel lân cận, triệt tiêu chi tiết cao tần. | Ảnh chụp bị out-net hoặc áp dụng bộ lọc làm mịn. |
| **6. Co giãn kích thước** | `Resize (0.75x)`, `(0.5x)` | Thu nhỏ ảnh xuống 75% hoặc 50% (`INTER_AREA`) rồi phóng lại kích thước gốc (`INTER_LINEAR`). | Website/mạng xã hội tự động thu nhỏ ảnh để tối ưu băng thông. |
| **7. Cắt viền ảnh** | `Crop (5%)`, `(10%)` | Cắt bỏ 5% hoặc 10% viền ở cả 4 cạnh rồi điền đen (`0`) giữ nguyên kích thước ảnh. | Người dùng cắt bỏ lề hoặc xóa logo ở mép ảnh. |

### 3.2. Các độ đo đánh giá (`common/utils.py`)
Đánh giá toàn diện 3 tiêu chí đối nghịch của thủy vân (**Tính vô hình – Độ bền vững – Dung lượng**) và hiệu năng:
- **PSNR (dB)** (*Peak Signal-to-Noise Ratio*): Đo độ sai lệch cường độ điểm ảnh giữa ảnh gốc và ảnh sau nhúng. Mục tiêu thường là `PSNR > 35 dB` để mắt thường không nhận ra sự khác biệt.
- **SSIM** (*Structural Similarity Index*, `channel_axis=-1`): Đo độ tương đồng về cấu trúc, độ sáng và độ tương phản theo cảm nhận thị giác người (tối đa `1.0`).
- **BER (%)** (*Bit Error Rate*): Tỷ lệ phần trăm số bit bị lật so với chuỗi bit payload gốc (`0%` là trích xuất hoàn hảo; `~50%` nghĩa là dữ liệu đã vỡ hoàn toàn tương đương đoán ngẫu nhiên).
- **BPP** (*Bits Per Pixel*): Tổng số bit nhúng trên mỗi điểm ảnh `H × W`, thể hiện dung lượng nhúng.
- **Runtime (ms)**: Tổng thời gian nhúng và trích xuất trên CPU.
- **Difference Map (`gain=20`)**: Ảnh khuếch đại sai khác `|ảnh gốc - ảnh sau nhúng| × 20` để quan sát trực quan vị trí và phân bố năng lượng thủy vân.

### 3.3. 3 Kịch bản thực nghiệm (`benchmark.py`) & Kết quả trên 24 ảnh Kodak24
1. **Exp 1 – LSB Capacity vs. Quality** (`results/exp1_lsb_bits.csv`): So sánh `1-bit`, `2-bit`, `3-bit` ở chế độ `No Attack` để chứng minh tăng số bit LSB làm tăng sức chứa tuyến tính (`3 → 6 → 9 BPP`) nhưng làm giảm chất lượng ảnh khi lấp đầy dung lượng (`PSNR: 51.14 → 44.09 → 37.86 dB`).
2. **Exp 2 – DWT-DCT Alpha Trade-off** (`results/exp2_alpha_tradeoff.csv`, `results/plot_alpha_tradeoff.png`): Quét `alpha ∈ [5, 10, 20, 30, 50]` để minh họa sự đánh đổi trực tiếp giữa **PSNR (No Attack)** giảm dần (`49.24 → 41.36 dB`) và **BER (JPEG Q=50)** giảm mạnh (`26.67% → 0.00%`).
3. **Exp 3 – Main Benchmark** (`results/benchmark_summary.csv`, `results/plot_ber_comparison.png`, `results/plot_jpeg_robustness.png`, `results/diff_map_sample.png`): Đối chiếu `LSB (1-bit)` vs. `DWT-DCT (alpha=35, repeat=3)` qua toàn bộ 15 phép tấn công trên 24 ảnh Kodak:

| Tiêu chí / Phép tấn công | LSB (1-bit) | DWT-DCT (`LL`, `alpha=35`, `repeat=3`) |
| :--- | :---: | :---: |
| **PSNR / SSIM sau nhúng** | `86.33 dB` / `1.00000` | `43.52 dB` / `0.98711` |
| **No Attack (PNG Lossless)** | `0.00%` | `0.00%` |
| **JPEG Q=90 / Q=70 / Q=50 / Q=30** | `50.01% / 50.34% / 50.45% / 50.79%` | **`0.00% / 0.00% / 0.03% / 3.62%`** |
| **Gaussian Noise (sigma=5 / 15)** | `51.34% / 46.30%` | **`0.00% / 0.01%`** |
| **Salt & Pepper (1% / 3%)** | **`0.00% / 0.33%`** | `0.51% / 5.62%` |
| **Gaussian Blur (3x3 / 5x5)** | `53.36% / 49.37%` | **`0.04% / 0.23%`** |
| **Resize (0.75x / 0.5x)** | `35.36% / 55.02%` | **`0.03% / 0.00%`** |
| **Crop (5% / 10%)** | `42.76% / 42.76%` | **`1.45% / 6.78%`** |
| **Thời gian chạy trung bình** | `~0.97 ms` | `~60.3 ms` |

---

## 4. Cài đặt & Cách chạy

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ 3 thực nghiệm trên tập Kodak24 (xuất CSV & biểu đồ vào results/)
python benchmark.py

# (Tùy chọn) Chạy thử nhanh trên 3 ảnh đầu tiên
python benchmark.py --max-images 3

# 3. Khởi chạy giao diện Demo Gradio (mở http://127.0.0.1:7860 trên trình duyệt)
python app.py
```
