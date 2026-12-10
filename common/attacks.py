"""Bộ 7 nhóm tấn công (Attack Simulations) đánh giá độ bền vững của thủy vân."""

from typing import Callable
import cv2
import numpy as np

RANDOM_SEED = 42


def _no_attack(img: np.ndarray) -> np.ndarray:
    """Encode/decode PNG không nén mất dữ liệu (lossless)."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Không thể mã hóa PNG.")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _jpeg_attack(img: np.ndarray, quality: int) -> np.ndarray:
    """Nén ảnh mất dữ liệu JPEG với hệ số chất lượng Q."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"Không thể mã hóa JPEG Q={quality}.")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """Cộng nhiễu trắng chuẩn Gaussian N(0, sigma^2) với seed cố định."""
    rng = np.random.default_rng(RANDOM_SEED)
    noise = rng.normal(0.0, float(sigma), size=img.shape)
    noisy = np.round(img.astype(np.float32) + noise)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _salt_and_pepper(img: np.ndarray, amount: float) -> np.ndarray:
    """Nhiễu muối tiêu (Salt & Pepper) với tỷ lệ điểm ảnh bị nhiễu = amount."""
    rng = np.random.default_rng(RANDOM_SEED)
    out = img.copy()
    prob = rng.random(img.shape[:2])
    out[prob < (amount / 2.0)] = 0      # Tiêu (đen)
    out[prob >= 1.0 - (amount / 2.0)] = 255  # Muối (trắng)
    return out


def _gaussian_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    """Làm mờ ảnh bằng bộ lọc thông thấp Gaussian kích thước ksize x ksize."""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def _resize_attack(img: np.ndarray, scale: float) -> np.ndarray:
    """Thu nhỏ ảnh theo tỷ lệ scale rồi phóng lại đúng kích thước gốc."""
    h, w = img.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _crop_attack(img: np.ndarray, ratio: float) -> np.ndarray:
    """Cắt bỏ phần viền theo tỷ lệ ratio mỗi cạnh rồi điền đen giữ nguyên kích thước gốc."""
    h, w = img.shape[:2]
    dy = int(round(h * ratio))
    dx = int(round(w * ratio))
    out = np.zeros_like(img)
    out[dy : h - dy, dx : w - dx] = img[dy : h - dy, dx : w - dx]
    return out


# Danh mục thống nhất toàn bộ 15 phép thử thuộc 7 nhóm tấn công
ATTACK_REGISTRY: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "No Attack": _no_attack,
    "JPEG Q=90": lambda img: _jpeg_attack(img, 90),
    "JPEG Q=70": lambda img: _jpeg_attack(img, 70),
    "JPEG Q=50": lambda img: _jpeg_attack(img, 50),
    "JPEG Q=30": lambda img: _jpeg_attack(img, 30),
    "Gaussian Noise (sigma=5)": lambda img: _gaussian_noise(img, 5.0),
    "Gaussian Noise (sigma=15)": lambda img: _gaussian_noise(img, 15.0),
    "Salt & Pepper (1%)": lambda img: _salt_and_pepper(img, 0.01),
    "Salt & Pepper (3%)": lambda img: _salt_and_pepper(img, 0.03),
    "Gaussian Blur (3x3)": lambda img: _gaussian_blur(img, 3),
    "Gaussian Blur (5x5)": lambda img: _gaussian_blur(img, 5),
    "Resize (0.75x)": lambda img: _resize_attack(img, 0.75),
    "Resize (0.5x)": lambda img: _resize_attack(img, 0.50),
    "Crop (5%)": lambda img: _crop_attack(img, 0.05),
    "Crop (10%)": lambda img: _crop_attack(img, 0.10),
}

ATTACK_NAMES: list[str] = list(ATTACK_REGISTRY.keys())


def apply_attack(image_bgr: np.ndarray, attack_name: str) -> np.ndarray:
    """Áp dụng một phép tấn công lên ảnh BGR theo tên chuẩn trong ATTACK_REGISTRY."""
    if attack_name not in ATTACK_REGISTRY:
        raise ValueError(
            f"Attack '{attack_name}' không hợp lệ. Các lựa chọn: {ATTACK_NAMES}"
        )
    return ATTACK_REGISTRY[attack_name](image_bgr)
