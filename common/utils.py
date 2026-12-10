"""Tiện ích chuyển đổi chuỗi UTF-8 <-> chuỗi bit và các độ đo đánh giá thủy vân."""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

HEADER_BITS = 16
MAX_PAYLOAD_BITS = (1 << HEADER_BITS) - 1  # Tối đa 65535 bit payload


def text_to_payload_bits(text: str) -> list[int]:
    """Mã hóa chuỗi tiếng Việt UTF-8 thành danh sách bit 0/1 (chưa gồm header)."""
    data = text.encode("utf-8")
    bits = [int(b) for byte in data for b in f"{byte:08b}"]
    if len(bits) > MAX_PAYLOAD_BITS:
        raise ValueError(
            f"Chuỗi quá dài ({len(bits)} bit), vượt giới hạn header 16-bit ({MAX_PAYLOAD_BITS} bit)."
        )
    return bits


def add_header(payload_bits: list[int]) -> list[int]:
    """Gắn thêm 16-bit header ở đầu để lưu tổng số bit của payload (Blind Watermarking)."""
    bit_len = len(payload_bits)
    if bit_len > MAX_PAYLOAD_BITS:
        raise ValueError(f"Độ dài payload ({bit_len}) vượt quá 16-bit header ({MAX_PAYLOAD_BITS}).")
    header = [int(b) for b in f"{bit_len:016b}"]
    return header + list(payload_bits)


def text_to_bits(text: str, with_header: bool = True) -> list[int]:
    """Mã hóa chuỗi UTF-8 sang mảng bit 0/1, mặc định kèm 16-bit header ở đầu."""
    payload_bits = text_to_payload_bits(text)
    return add_header(payload_bits) if with_header else payload_bits


def parse_header(header_bits: list[int]) -> int:
    """Đọc số bit payload từ 16-bit header đầu tiên."""
    if len(header_bits) < HEADER_BITS:
        return 0
    val = 0
    for b in header_bits[:HEADER_BITS]:
        val = (val << 1) | (1 if b else 0)
    return val


def bits_to_text(payload_bits: list[int]) -> str:
    """Giải mã mảng bit payload (không gồm header) về chuỗi UTF-8 an toàn."""
    n_bytes = len(payload_bits) // 8
    byte_arr = bytearray(n_bytes)
    for i in range(n_bytes):
        val = 0
        for b in payload_bits[i * 8 : (i + 1) * 8]:
            val = (val << 1) | (1 if b else 0)
        byte_arr[i] = val
    # Dùng errors="replace" để không bị crash khi có bit bị lật do tấn công
    return bytes(byte_arr).decode("utf-8", errors="replace")


def compute_psnr(orig_bgr: np.ndarray, wm_bgr: np.ndarray) -> float:
    """Tính chỉ số PSNR (dB) đánh giá chất lượng ảnh sau nhúng (càng cao càng tốt)."""
    if np.array_equal(orig_bgr, wm_bgr):
        return 100.0
    return float(
        peak_signal_noise_ratio(
            orig_bgr.astype(np.float32), wm_bgr.astype(np.float32), data_range=255.0
        )
    )


def compute_ssim(orig_bgr: np.ndarray, wm_bgr: np.ndarray) -> float:
    """Tính độ tương đồng cấu trúc SSIM trên ảnh màu BGR (tiệm cận 1.0 là tốt nhất)."""
    return float(
        structural_similarity(
            orig_bgr.astype(np.float32),
            wm_bgr.astype(np.float32),
            data_range=255.0,
            channel_axis=-1,
        )
    )


def compute_ber(orig_bits: list[int], extr_bits: list[int]) -> float:
    """Tính tỷ lệ lỗi bit BER (%) giữa chuỗi bit gốc và chuỗi bit trích xuất."""
    total = len(orig_bits)
    if total == 0:
        return 0.0
    errors = 0
    for i, b_orig in enumerate(orig_bits):
        if i >= len(extr_bits) or int(extr_bits[i]) != int(b_orig):
            errors += 1
    return (errors / total) * 100.0


def compute_bpp(num_bits: int, image_shape: tuple[int, ...]) -> float:
    """Tính mật độ nhúng BPP (Bits Per Pixel) = tổng số bit / (H * W)."""
    h, w = image_shape[:2]
    return float(num_bits) / float(h * w)


def difference_map(orig: np.ndarray, wm: np.ndarray, gain: float = 20.0) -> np.ndarray:
    """Tạo bản đồ sai khác khuếch đại |orig - wm| * gain để trực quan hóa vị trí nhúng."""
    diff = np.abs(orig.astype(np.float32) - wm.astype(np.float32)) * float(gain)
    return np.clip(diff, 0, 255).astype(np.uint8)
