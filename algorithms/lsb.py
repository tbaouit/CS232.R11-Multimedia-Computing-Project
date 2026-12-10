"""Miền không gian (Spatial Domain): Thuật toán thủy vân LSB (1, 2, 3-bit) dùng NumPy vectorized."""

import numpy as np
from common.utils import HEADER_BITS, bits_to_text, parse_header, text_to_bits

VALID_NUM_BITS = (1, 2, 3)


def _validate_params(image_bgr: np.ndarray, num_bits: int) -> None:
    """Kiểm tra tính hợp lệ của ảnh BGR đầu vào và số bit LSB."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải là ảnh màu BGR 3 kênh (H, W, 3).")
    if num_bits not in VALID_NUM_BITS:
        raise ValueError(f"num_bits phải thuộc {VALID_NUM_BITS}, nhận được {num_bits}.")


def get_max_capacity_bits(image_bgr: np.ndarray, **kwargs) -> int:
    """Tính tổng dung lượng bit tối đa có thể nhúng vào ảnh trên cả 3 kênh BGR."""
    num_bits = int(kwargs.get("num_bits", 1))
    _validate_params(image_bgr, num_bits)
    h, w, c = image_bgr.shape
    return int(h * w * c * num_bits)


def embed(image_bgr: np.ndarray, text: str, **kwargs) -> np.ndarray:
    """Nhúng chuỗi UTF-8 (kèm 16-bit header) vào k bit thấp nhất (LSB) của 3 kênh BGR."""
    num_bits = int(kwargs.get("num_bits", 1))
    max_cap = get_max_capacity_bits(image_bgr, num_bits=num_bits)

    bits = text_to_bits(text, with_header=True)
    total_bits = len(bits)
    if total_bits > max_cap:
        raise ValueError(
            f"Độ dài chuỗi bit ({total_bits} bit) vượt quá sức chứa LSB của ảnh ({max_cap} bit)."
        )

    # Đệm thêm bit 0 ở cuối để tổng số bit chia hết cho num_bits khi gộp nhóm
    pad_len = (num_bits - (total_bits % num_bits)) % num_bits
    bit_arr = np.array(bits + [0] * pad_len, dtype=np.uint8)
    n_values = len(bit_arr) // num_bits

    # Gộp mỗi nhóm num_bits thành 1 giá trị nguyên trong [0, 2^num_bits - 1]
    shifts = np.arange(num_bits - 1, -1, -1, dtype=np.uint8)
    packed = np.sum(bit_arr.reshape(n_values, num_bits) << shifts, axis=1, dtype=np.uint8)

    # Xóa num_bits thấp nhất của các byte ảnh và ghi đè giá trị mới bằng phép OR bit
    flat = image_bgr.reshape(-1).copy()
    clear_mask = np.uint8(0xFF ^ ((1 << num_bits) - 1))
    flat[:n_values] = (flat[:n_values] & clear_mask) | packed
    return flat.reshape(image_bgr.shape)


def _extract_raw_bits(flat: np.ndarray, n_bits: int, num_bits: int) -> np.ndarray:
    """Trích xuất nhanh n_bits đầu tiên từ mảng phẳng các kênh màu bằng phép dịch bit."""
    if n_bits <= 0:
        return np.empty(0, dtype=np.uint8)
    n_values = (n_bits + num_bits - 1) // num_bits
    shifts = np.arange(num_bits - 1, -1, -1, dtype=np.uint8)
    vals = flat[:n_values, np.newaxis]
    bits = ((vals >> shifts) & 1).reshape(-1)
    return bits[:n_bits]


def extract(
    image_bgr: np.ndarray, expected_bit_len: int | None = None, **kwargs
) -> tuple[str, list[int]]:
    """Trích xuất chuỗi văn bản và mảng bit payload từ ảnh đã nhúng LSB."""
    num_bits = int(kwargs.get("num_bits", 1))
    max_cap = get_max_capacity_bits(image_bgr, num_bits=num_bits)
    if max_cap < HEADER_BITS:
        raise ValueError("Ảnh quá nhỏ, không đủ chứa 16-bit header.")

    flat = image_bgr.reshape(-1)
    max_payload = max_cap - HEADER_BITS

    if expected_bit_len is None:
        # Blind Extraction: đọc 16-bit header đầu tiên để xác định độ dài payload
        header_bits = _extract_raw_bits(flat, HEADER_BITS, num_bits).tolist()
        payload_len = min(parse_header(header_bits), max_payload)
    else:
        if expected_bit_len < 0 or expected_bit_len > max_payload:
            raise ValueError(
                f"expected_bit_len ({expected_bit_len}) vượt ngoài giới hạn hợp lệ [0, {max_payload}]."
            )
        payload_len = int(expected_bit_len)

    all_bits = _extract_raw_bits(flat, HEADER_BITS + payload_len, num_bits)
    payload_bits = all_bits[HEADER_BITS : HEADER_BITS + payload_len].astype(int).tolist()
    text = bits_to_text(payload_bits)
    return text, payload_bits
