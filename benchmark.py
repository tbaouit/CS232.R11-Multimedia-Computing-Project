"""Script thực nghiệm đánh giá toàn diện LSB vs. DWT-DCT trên bộ dữ liệu Kodak24."""

import os

# Giới hạn số luồng OpenBLAS/OMP mặc định để tránh cấp phát thừa bộ nhớ ảo trên Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
from pathlib import Path
import time

import cv2
cv2.setNumThreads(2)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import dwt_dct, lsb
from common.attacks import ATTACK_NAMES, apply_attack
from common.utils import (
    compute_ber,
    compute_bpp,
    compute_psnr,
    compute_ssim,
    difference_map,
    text_to_bits,
)

TEXT = "UIT-CS232 | Bản quyền Nhóm - 2026"


def load_dataset(data_dir: str, max_images: int | None = None) -> list[tuple[str, np.ndarray]]:
    """Đọc toàn bộ ảnh PNG/BMP trong thư mục dữ liệu."""
    folder = Path(data_dir)
    if not folder.exists() and Path("data").exists():
        folder = Path("data")

    paths = sorted(
        list(folder.glob("*.png"))
        + list(folder.glob("*.bmp"))
        + list(folder.glob("*.PNG"))
        + list(folder.glob("*.BMP"))
    )
    # Loại bỏ trùng lặp trên hệ thống file không phân biệt hoa thường (Windows)
    unique_paths: list[Path] = []
    seen = set()
    for p in paths:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique_paths.append(p)

    if max_images is not None and max_images > 0:
        unique_paths = unique_paths[:max_images]

    if not unique_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh PNG/BMP nào trong '{folder}'.")

    dataset: list[tuple[str, np.ndarray]] = []
    for p in unique_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            dataset.append((p.name, img))
    return dataset


def run_exp1_lsb_bits(dataset: list[tuple[str, np.ndarray]], out_dir: Path) -> pd.DataFrame:
    """Exp 1: Đánh giá sự đánh đổi Dung lượng (Capacity) và Chất lượng ảnh của LSB (1, 2, 3-bit)."""
    orig_payload = text_to_bits(TEXT, with_header=False)
    total_embedded_bits = len(text_to_bits(TEXT, with_header=True))
    rng = np.random.default_rng(42)
    rows = []

    for num_bits in (1, 2, 3):
        caps, cap_bpps, emb_bpps, psnrs, psnrs_full, ssims, bers, times_ms = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        clear_mask = np.uint8(0xFF ^ ((1 << num_bits) - 1))
        for _, img in dataset:
            cap = lsb.get_max_capacity_bits(img, num_bits=num_bits)
            t0 = time.perf_counter()
            wm = lsb.embed(img, TEXT, num_bits=num_bits)
            att = apply_attack(wm, "No Attack")
            _, extr_bits = lsb.extract(att, expected_bit_len=len(orig_payload), num_bits=num_bits)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Đo thêm PSNR khi lấp đầy 100% sức chứa để thấy rõ sự suy giảm chất lượng 1 -> 2 -> 3 bit
            rand_payload = rng.integers(0, 1 << num_bits, size=img.shape, dtype=np.uint8)
            wm_full = (img & clear_mask) | rand_payload

            caps.append(cap)
            cap_bpps.append(compute_bpp(cap, img.shape))
            emb_bpps.append(compute_bpp(total_embedded_bits, img.shape))
            psnrs.append(compute_psnr(img, wm))
            psnrs_full.append(compute_psnr(img, wm_full))
            ssims.append(compute_ssim(img, wm))
            bers.append(compute_ber(orig_payload, extr_bits))
            times_ms.append(dt_ms)

        rows.append(
            {
                "num_bits": num_bits,
                "max_capacity_bits": int(np.mean(caps)),
                "max_capacity_bpp": round(float(np.mean(cap_bpps)), 2),
                "embedded_bits": total_embedded_bits,
                "psnr_text_db": round(float(np.mean(psnrs)), 2),
                "psnr_full_capacity_db": round(float(np.mean(psnrs_full)), 2),
                "ssim": round(float(np.mean(ssims)), 6),
                "ber_percent": round(float(np.mean(bers)), 4),
                "runtime_ms": round(float(np.mean(times_ms)), 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp1_lsb_bits.csv", index=False)
    gc.collect()
    return df


def run_exp2_alpha_tradeoff(dataset: list[tuple[str, np.ndarray]], out_dir: Path) -> pd.DataFrame:
    """Exp 2: Quét cường độ alpha của DWT-DCT đo đánh đổi PSNR (No Attack) và BER (JPEG Q=50)."""
    alphas = [5, 10, 20, 30, 50]
    orig_payload = text_to_bits(TEXT, with_header=False)
    rows = []

    for alpha in alphas:
        psnrs, ssims, bers_no, bers_j50, times_ms = [], [], [], [], []
        for _, img in dataset:
            t0 = time.perf_counter()
            wm = dwt_dct.embed(img, TEXT, alpha=alpha, repeat=dwt_dct.DEFAULT_REPEAT)
            dt_embed = time.perf_counter() - t0

            psnrs.append(compute_psnr(img, wm))
            ssims.append(compute_ssim(img, wm))

            att_no = apply_attack(wm, "No Attack")
            _, bits_no = dwt_dct.extract(
                att_no,
                expected_bit_len=len(orig_payload),
                alpha=alpha,
                repeat=dwt_dct.DEFAULT_REPEAT,
            )
            bers_no.append(compute_ber(orig_payload, bits_no))

            t1 = time.perf_counter()
            att_j50 = apply_attack(wm, "JPEG Q=50")
            _, bits_j50 = dwt_dct.extract(
                att_j50,
                expected_bit_len=len(orig_payload),
                alpha=alpha,
                repeat=dwt_dct.DEFAULT_REPEAT,
            )
            dt_ext = time.perf_counter() - t1

            bers_j50.append(compute_ber(orig_payload, bits_j50))
            times_ms.append((dt_embed + dt_ext) * 1000.0)
        gc.collect()

        rows.append(
            {
                "alpha": alpha,
                "psnr_no_attack_db": round(float(np.mean(psnrs)), 2),
                "ssim_no_attack": round(float(np.mean(ssims)), 5),
                "ber_no_attack_percent": round(float(np.mean(bers_no)), 3),
                "ber_jpeg50_percent": round(float(np.mean(bers_j50)), 3),
                "runtime_ms": round(float(np.mean(times_ms)), 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp2_alpha_tradeoff.csv", index=False)

    # Vẽ biểu đồ 2 trục (Dual-Axis): PSNR vs. BER dưới JPEG Q=50
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=200)
    color_psnr = "#1f77b4"
    color_ber = "#d62728"

    ax1.set_xlabel("Cường độ nhúng Alpha", fontsize=11)
    ax1.set_ylabel("PSNR - No Attack (dB)", color=color_psnr, fontsize=11)
    l1 = ax1.plot(
        df["alpha"],
        df["psnr_no_attack_db"],
        marker="o",
        linewidth=2.2,
        color=color_psnr,
        label="PSNR (No Attack)",
    )
    ax1.axhline(35.0, color=color_psnr, linestyle="--", alpha=0.45, label="Ngưỡng PSNR = 35 dB")
    ax1.tick_params(axis="y", labelcolor=color_psnr)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.set_ylabel("BER dưới JPEG Q=50 (%)", color=color_ber, fontsize=11)
    l2 = ax2.plot(
        df["alpha"],
        df["ber_jpeg50_percent"],
        marker="s",
        linewidth=2.2,
        color=color_ber,
        label="BER (JPEG Q=50)",
    )
    ax2.tick_params(axis="y", labelcolor=color_ber)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="center right")
    plt.title("Đánh đổi Chất lượng ảnh (PSNR) và Độ bền JPEG Q=50 theo Alpha (DWT-DCT)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_alpha_tradeoff.png")
    plt.close(fig)
    gc.collect()
    return df


def run_exp3_main_benchmark(dataset: list[tuple[str, np.ndarray]], out_dir: Path) -> pd.DataFrame:
    """Exp 3: So sánh toàn diện LSB (1-bit) và DWT-DCT (alpha tối ưu, repeat=3) qua 15 phép tấn công."""
    orig_payload = text_to_bits(TEXT, with_header=False)
    opt_alpha = dwt_dct.DEFAULT_ALPHA
    opt_repeat = dwt_dct.DEFAULT_REPEAT

    methods = [
        (
            "LSB (1-bit)",
            lambda img: lsb.embed(img, TEXT, num_bits=1),
            lambda img: lsb.extract(img, expected_bit_len=len(orig_payload), num_bits=1),
        ),
        (
            f"DWT-DCT (alpha={int(opt_alpha)}, repeat={opt_repeat})",
            lambda img: dwt_dct.embed(img, TEXT, alpha=opt_alpha, repeat=opt_repeat),
            lambda img: dwt_dct.extract(
                img, expected_bit_len=len(orig_payload), alpha=opt_alpha, repeat=opt_repeat
            ),
        ),
    ]

    # Duyệt từng ảnh để tối ưu bộ nhớ RAM và tận dụng bộ nhớ đệm CPU
    rows = []
    for method_name, embed_fn, extract_fn in methods:
        acc = {
            att: {"psnr_wm": [], "ssim_wm": [], "psnr_att": [], "ssim_att": [], "ber": [], "rt": []}
            for att in ATTACK_NAMES
        }
        for _, img in dataset:
            t0 = time.perf_counter()
            wm = embed_fn(img)
            emb_ms = (time.perf_counter() - t0) * 1000.0
            p_wm = compute_psnr(img, wm)
            s_wm = compute_ssim(img, wm)

            for attack_name in ATTACK_NAMES:
                att = apply_attack(wm, attack_name)
                t1 = time.perf_counter()
                _, extr_bits = extract_fn(att)
                ext_ms = (time.perf_counter() - t1) * 1000.0

                bucket = acc[attack_name]
                bucket["psnr_wm"].append(p_wm)
                bucket["ssim_wm"].append(s_wm)
                bucket["psnr_att"].append(compute_psnr(img, att))
                bucket["ssim_att"].append(compute_ssim(img, att))
                bucket["ber"].append(compute_ber(orig_payload, extr_bits))
                bucket["rt"].append(emb_ms + ext_ms)
            gc.collect()

        for attack_name in ATTACK_NAMES:
            bucket = acc[attack_name]
            rows.append(
                {
                    "algorithm": method_name,
                    "attack": attack_name,
                    "psnr_wm_db": round(float(np.mean(bucket["psnr_wm"])), 2),
                    "ssim_wm": round(float(np.mean(bucket["ssim_wm"])), 5),
                    "psnr_attacked_db": round(float(np.mean(bucket["psnr_att"])), 2),
                    "ssim_attacked": round(float(np.mean(bucket["ssim_att"])), 5),
                    "ber_percent": round(float(np.mean(bucket["ber"])), 2),
                    "runtime_ms": round(float(np.mean(bucket["rt"])), 2),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    lsb_label = methods[0][0]
    dwt_label = methods[1][0]
    df_lsb = df[df["algorithm"] == lsb_label].set_index("attack").loc[ATTACK_NAMES]
    df_dwt = df[df["algorithm"] == dwt_label].set_index("attack").loc[ATTACK_NAMES]

    # 1. Biểu đồ cột so sánh BER trên toàn bộ 15 phép tấn công
    y_pos = np.arange(len(ATTACK_NAMES))
    bar_h = 0.38
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=200)
    ax.barh(y_pos - bar_h / 2, df_lsb["ber_percent"], height=bar_h, label=lsb_label, color="#ff7f0e")
    ax.barh(y_pos + bar_h / 2, df_dwt["ber_percent"], height=bar_h, label=dwt_label, color="#1f77b4")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ATTACK_NAMES, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Tỷ lệ lỗi bit - BER (%) [Thấp hơn là tốt hơn]", fontsize=11)
    ax.set_title("So sánh Độ bền Thủy vân (BER %) giữa LSB và DWT-DCT qua các Tấn công", fontsize=12)
    ax.set_xlim(0, 62)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_ber_comparison.png")
    plt.close(fig)

    # 2. Biểu đồ đường độ bền theo mức nén JPEG
    jpeg_attacks = ["No Attack", "JPEG Q=90", "JPEG Q=70", "JPEG Q=50", "JPEG Q=30"]
    x_labels = ["PNG (Lossless)", "JPEG Q=90", "JPEG Q=70", "JPEG Q=50", "JPEG Q=30"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(
        x_labels,
        df_lsb.loc[jpeg_attacks, "ber_percent"],
        marker="o",
        linewidth=2.2,
        color="#ff7f0e",
        label=lsb_label,
    )
    ax.plot(
        x_labels,
        df_dwt.loc[jpeg_attacks, "ber_percent"],
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        label=dwt_label,
    )
    ax.set_ylabel("BER (%)", fontsize=11)
    ax.set_xlabel("Mức độ nén ảnh", fontsize=11)
    ax.set_title("Độ bền Thủy vân trước tấn công nén JPEG", fontsize=12)
    ax.set_ylim(-2, 58)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "plot_jpeg_robustness.png")
    plt.close(fig)

    # 3. Lưu bộ ảnh Difference Map mẫu trên ảnh đầu tiên của dataset
    sample_name, sample_bgr = dataset[0]
    wm_lsb = lsb.embed(sample_bgr, TEXT, num_bits=1)
    wm_dwt = dwt_dct.embed(sample_bgr, TEXT, alpha=opt_alpha, repeat=opt_repeat)
    diff_lsb = difference_map(sample_bgr, wm_lsb, gain=20)
    diff_dwt = difference_map(sample_bgr, wm_dwt, gain=20)

    def _to_rgb(bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), dpi=200)
    axes[0, 0].imshow(_to_rgb(sample_bgr))
    axes[0, 0].set_title(f"Ảnh gốc ({sample_name})")
    axes[0, 1].imshow(_to_rgb(wm_lsb))
    axes[0, 1].set_title(f"LSB 1-bit (PSNR={compute_psnr(sample_bgr, wm_lsb):.2f} dB)")
    axes[0, 2].imshow(_to_rgb(diff_lsb))
    axes[0, 2].set_title("Difference Map LSB (gain=20x)")

    axes[1, 0].imshow(_to_rgb(sample_bgr))
    axes[1, 0].set_title(f"Ảnh gốc ({sample_name})")
    axes[1, 1].imshow(_to_rgb(wm_dwt))
    axes[1, 1].set_title(f"DWT-DCT (PSNR={compute_psnr(sample_bgr, wm_dwt):.2f} dB)")
    axes[1, 2].imshow(_to_rgb(diff_dwt))
    axes[1, 2].set_title("Difference Map DWT-DCT (gain=20x)")

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Trực quan hóa Ảnh sau nhúng và Bản đồ sai khác (Difference Map)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "diff_map_sample.png")
    plt.close(fig)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LSB vs. DWT-DCT Watermarking")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/kodak24",
        help="Thư mục chứa tập ảnh kiểm thử (mặc định: data/kodak24)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Giới hạn số lượng ảnh chạy thử nhanh (ví dụ: --max-images 3)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Thư mục lưu kết quả CSV và biểu đồ (mặc định: results)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.data_dir, args.max_images)
    print(f"[*] Đã nạp {len(dataset)} ảnh từ '{args.data_dir}'. Chuỗi nhúng: '{TEXT}'")

    print("[1/3] Đang chạy Exp 1: LSB Capacity vs. Quality...")
    df1 = run_exp1_lsb_bits(dataset, out_dir)
    print(df1.to_string(index=False))

    print("\n[2/3] Đang chạy Exp 2: DWT-DCT Alpha Trade-off...")
    df2 = run_exp2_alpha_tradeoff(dataset, out_dir)
    print(df2.to_string(index=False))

    print("\n[3/3] Đang chạy Exp 3: Main Benchmark (LSB vs. DWT-DCT qua toàn bộ attacks)...")
    df3 = run_exp3_main_benchmark(dataset, out_dir)
    print(df3.to_string(index=False))
    print(f"\n[OK] Hoàn tất! Toàn bộ file CSV và biểu đồ đã được lưu tại '{out_dir}/'.")


if __name__ == "__main__":
    main()
