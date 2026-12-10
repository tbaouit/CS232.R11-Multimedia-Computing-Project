"""Miền tần số (Frequency Domain): Thủy vân kết hợp 1-level Haar DWT + 8x8 DCT + Majority Voting."""

import cv2
import numpy as np
import pywt
from common.utils import HEADER_BITS, bits_to_text, parse_header, text_to_bits

POS1 = (4, 3)
POS2 = (3, 4)
DEFAULT_ALPHA = 35.0
DEFAULT_REPEAT = 3
DEFAULT_SUBBAND = "LL"
VALID_SUBBANDS = ("LL", "LH", "HL", "HH")


def _validate_params(
    image_bgr: np.ndarray, alpha: float, repeat: int, subband: str
) -> None:
    """Kiểm tra tham số đầu vào của thuật toán DWT-DCT."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải là ảnh màu BGR 3 kênh (H, W, 3).")
    if alpha <= 0:
        raise ValueError(f"Cường độ nhúng alpha phải > 0, nhận được {alpha}.")
    if repeat < 1:
        raise ValueError(f"Số lần lặp repeat phải >= 1, nhận được {repeat}.")
    if subband not in VALID_SUBBANDS:
        raise ValueError(f"Băng tần DWT phải thuộc {VALID_SUBBANDS}, nhận được '{subband}'.")


def _bgr_to_ycrcb_f32(image_bgr: np.ndarray) -> np.ndarray:
    """Chuyển BGR uint8 sang YCrCb float32 thang [0, 255] không mất độ chính xác."""
    bgr_norm = image_bgr.astype(np.float32) / 255.0
    return cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2YCrCb) * 255.0


def _ycrcb_f32_to_bgr(ycrcb: np.ndarray) -> np.ndarray:
    """Chuyển YCrCb float32 thang [0, 255] ngược về BGR uint8 an toàn."""
    bgr_f32 = cv2.cvtColor(ycrcb / 255.0, cv2.COLOR_YCrCb2BGR) * 255.0
    return np.clip(np.round(bgr_f32), 0, 255).astype(np.uint8)


def _pad_to_16(channel_2d: np.ndarray) -> np.ndarray:
    """Đệm biên (edge padding) để chiều cao và chiều rộng đều chia hết cho 16."""
    h, w = channel_2d.shape
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    if pad_h == 0 and pad_w == 0:
        return channel_2d.copy()
    return np.pad(channel_2d, ((0, pad_h), (0, pad_w)), mode="edge")


def get_max_capacity_bits(image_bgr: np.ndarray, **kwargs) -> int:
    """Tính số bit tối đa nhúng được trên băng tần DWT với hệ số lặp repeat."""
    alpha = float(kwargs.get("alpha", DEFAULT_ALPHA))
    repeat = int(kwargs.get("repeat", DEFAULT_REPEAT))
    subband = str(kwargs.get("subband", DEFAULT_SUBBAND)).upper()
    _validate_params(image_bgr, alpha, repeat, subband)

    h, w = image_bgr.shape[:2]
    h_pad = h + ((16 - (h % 16)) % 16)
    w_pad = w + ((16 - (w % 16)) % 16)
    # Sau 1 tầng DWT kích thước giảm một nửa; chia tiếp khối 8x8 => mỗi khối ứng với 16x16 ảnh gốc
    total_blocks = (h_pad // 16) * (w_pad // 16)
    return int(total_blocks // repeat)


def embed(image_bgr: np.ndarray, text: str, **kwargs) -> np.ndarray:
    """Nhúng chuỗi UTF-8 vào kênh độ sáng Y thông qua biến đổi Haar DWT + 8x8 DCT."""
    alpha = float(kwargs.get("alpha", DEFAULT_ALPHA))
    repeat = int(kwargs.get("repeat", DEFAULT_REPEAT))
    subband = str(kwargs.get("subband", DEFAULT_SUBBAND)).upper()
    max_cap = get_max_capacity_bits(
        image_bgr, alpha=alpha, repeat=repeat, subband=subband
    )

    bits = text_to_bits(text, with_header=True)
    if len(bits) > max_cap:
        raise ValueError(
            f"Độ dài chuỗi bit ({len(bits)} bit) vượt quá sức chứa DWT-DCT của ảnh "
            f"({max_cap} bit với repeat={repeat})."
        )

    h, w = image_bgr.shape[:2]
    ycrcb = _bgr_to_ycrcb_f32(image_bgr)
    y_pad = _pad_to_16(ycrcb[:, :, 0])

    # Biến đổi sóng nhỏ rời rạc 1 tầng Haar
    ll, (lh, hl, hh) = pywt.dwt2(y_pad, "haar")
    bands = {"LL": ll, "LH": lh, "HL": hl, "HH": hh}
    target_band = bands[subband].astype(np.float32, copy=True)

    n_cols = target_band.shape[1] // 8

    # Nhúng phân tán mỗi bit lặp lại `repeat` lần ở các vùng không gian cách đều nhau
    for bit_idx, bit in enumerate(bits):
        for r in range(repeat):
            blk_idx = bit_idx + r * max_cap
            row = (blk_idx // n_cols) * 8
            col = (blk_idx % n_cols) * 8

            dct_blk = cv2.dct(target_band[row : row + 8, col : col + 8])
            c1 = float(dct_blk[POS1])
            c2 = float(dct_blk[POS2])
            mid = 0.5 * (c1 + c2)

            if bit == 1:
                # Bit 1: đảm bảo c1 - c2 >= alpha
                if c1 - c2 < alpha:
                    dct_blk[POS1] = mid + 0.5 * alpha
                    dct_blk[POS2] = mid - 0.5 * alpha
            else:
                # Bit 0: đảm bảo c2 - c1 >= alpha
                if c2 - c1 < alpha:
                    dct_blk[POS1] = mid - 0.5 * alpha
                    dct_blk[POS2] = mid + 0.5 * alpha

            rec_blk = cv2.idct(dct_blk)
            if subband == "LL":
                # Dịch nhẹ thành phần DC nếu khối LL bị bão hòa sáng/tối để tránh mất sóng AC khi clip uint8
                over_max = float(rec_blk.max()) - 506.0
                if over_max > 0.0:
                    rec_blk = rec_blk - over_max
                under_min = 4.0 - float(rec_blk.min())
                if under_min > 0.0:
                    rec_blk = rec_blk + under_min
            target_band[row : row + 8, col : col + 8] = rec_blk

    bands[subband] = target_band
    # Biến đổi ngược IDWT và cắt lại đúng kích thước gốc trước khi pad
    y_rec = pywt.idwt2((bands["LL"], (bands["LH"], bands["HL"], bands["HH"])), "haar")
    ycrcb[:, :, 0] = y_rec[:h, :w]
    return _ycrcb_f32_to_bgr(ycrcb)


def _extract_logical_bits(
    target_band: np.ndarray,
    start_bit: int,
    count: int,
    max_cap: int,
    repeat: int,
) -> list[int]:
    """Trích xuất `count` bit logic bằng bỏ phiếu đa số (Majority Voting) trên `repeat` khối."""
    n_cols = target_band.shape[1] // 8
    out_bits: list[int] = []

    for bit_idx in range(start_bit, start_bit + count):
        votes_one = 0
        margin_sum = 0.0
        for r in range(repeat):
            blk_idx = bit_idx + r * max_cap
            row = (blk_idx // n_cols) * 8
            col = (blk_idx % n_cols) * 8

            dct_blk = cv2.dct(target_band[row : row + 8, col : col + 8])
            diff = float(dct_blk[POS1]) - float(dct_blk[POS2])
            if diff > 0.0:
                votes_one += 1
            margin_sum += diff

        # Majority Voting (nếu repeat chẵn và hòa phiếu thì xét tổng chênh lệch hệ số)
        if votes_one * 2 > repeat:
            out_bits.append(1)
        elif votes_one * 2 < repeat:
            out_bits.append(0)
        else:
            out_bits.append(1 if margin_sum > 0.0 else 0)

    return out_bits


def extract(
    image_bgr: np.ndarray, expected_bit_len: int | None = None, **kwargs
) -> tuple[str, list[int]]:
    """Trích xuất văn bản và mảng bit payload từ ảnh đã nhúng DWT-DCT."""
    alpha = float(kwargs.get("alpha", DEFAULT_ALPHA))
    repeat = int(kwargs.get("repeat", DEFAULT_REPEAT))
    subband = str(kwargs.get("subband", DEFAULT_SUBBAND)).upper()
    max_cap = get_max_capacity_bits(
        image_bgr, alpha=alpha, repeat=repeat, subband=subband
    )
    if max_cap < HEADER_BITS:
        raise ValueError("Ảnh quá nhỏ, không đủ số khối 8x8 để chứa 16-bit header.")

    ycrcb = _bgr_to_ycrcb_f32(image_bgr)
    y_pad = _pad_to_16(ycrcb[:, :, 0])
    ll, (lh, hl, hh) = pywt.dwt2(y_pad, "haar")
    bands = {"LL": ll, "LH": lh, "HL": hl, "HH": hh}
    target_band = bands[subband].astype(np.float32)

    max_payload = max_cap - HEADER_BITS
    if expected_bit_len is None:
        # Blind Extraction: đọc 16-bit header để biết độ dài payload
        header_bits = _extract_logical_bits(target_band, 0, HEADER_BITS, max_cap, repeat)
        payload_len = min(parse_header(header_bits), max_payload)
    else:
        if expected_bit_len < 0 or expected_bit_len > max_payload:
            raise ValueError(
                f"expected_bit_len ({expected_bit_len}) vượt ngoài giới hạn hợp lệ [0, {max_payload}]."
            )
        payload_len = int(expected_bit_len)

    payload_bits = _extract_logical_bits(
        target_band, HEADER_BITS, payload_len, max_cap, repeat
    )
    text = bits_to_text(payload_bits)
    return text, payload_bits
