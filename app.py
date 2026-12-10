"""Giao diện Demo trực quan so sánh thủy vân ảnh LSB vs. DWT-DCT bằng Gradio."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import time

import cv2
import gradio as gr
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

DEFAULT_TEXT = "UIT-CS232 | Bản quyền Nhóm - 2026"
SAMPLE_IMAGE_PATH = Path("data/kodak24/01.png")


def _rgb_to_bgr(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb is None:
        raise gr.Error("Vui lòng tải lên một ảnh màu trước khi thực hiện.")
    if img_rgb.ndim == 2:
        return cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2BGR)
    if img_rgb.shape[2] == 4:
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _run_pipeline(
    img_bgr: np.ndarray,
    text: str,
    algo_name: str,
    num_bits: int,
    alpha: float,
    attack_name: str,
) -> dict:
    """Thực thi trọn vẹn chu trình Embed -> Attack -> Extract cho 1 thuật toán."""
    if not text:
        raise gr.Error("Vui lòng nhập chuỗi văn bản cần nhúng.")

    orig_payload = text_to_bits(text, with_header=False)
    total_bits = len(text_to_bits(text, with_header=True))

    try:
        t0 = time.perf_counter()
        if algo_name == "LSB":
            max_cap = lsb.get_max_capacity_bits(img_bgr, num_bits=num_bits)
            wm_bgr = lsb.embed(img_bgr, text, num_bits=num_bits)
            att_bgr = apply_attack(wm_bgr, attack_name)
            # Thử Blind Extraction để kiểm tra header; dùng expected_bit_len để đo BER chuẩn
            blind_txt, blind_bits = lsb.extract(att_bgr, expected_bit_len=None, num_bits=num_bits)
            known_txt, extr_bits = lsb.extract(
                att_bgr, expected_bit_len=len(orig_payload), num_bits=num_bits
            )
        else:
            rep = dwt_dct.DEFAULT_REPEAT
            max_cap = dwt_dct.get_max_capacity_bits(img_bgr, alpha=alpha, repeat=rep)
            wm_bgr = dwt_dct.embed(img_bgr, text, alpha=alpha, repeat=rep)
            att_bgr = apply_attack(wm_bgr, attack_name)
            blind_txt, blind_bits = dwt_dct.extract(
                att_bgr, expected_bit_len=None, alpha=alpha, repeat=rep
            )
            known_txt, extr_bits = dwt_dct.extract(
                att_bgr, expected_bit_len=len(orig_payload), alpha=alpha, repeat=rep
            )
        runtime_ms = (time.perf_counter() - t0) * 1000.0
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    # Nếu 16-bit header còn nguyên vẹn thì hiển thị kết quả Blind Extraction thực tế
    display_text = blind_txt if len(blind_bits) == len(orig_payload) else known_txt

    return {
        "wm_bgr": wm_bgr,
        "att_bgr": att_bgr,
        "diff_bgr": difference_map(img_bgr, wm_bgr, gain=20),
        "extracted_text": display_text,
        "psnr_wm": round(compute_psnr(img_bgr, wm_bgr), 2),
        "ssim_wm": round(compute_ssim(img_bgr, wm_bgr), 5),
        "psnr_att": round(compute_psnr(img_bgr, att_bgr), 2),
        "ber": round(compute_ber(orig_payload, extr_bits), 2),
        "bpp": round(compute_bpp(total_bits, img_bgr.shape), 5),
        "max_cap": max_cap,
        "runtime_ms": round(runtime_ms, 2),
    }


def single_test_handler(
    img_rgb: np.ndarray,
    text: str,
    algo_name: str,
    num_bits: int,
    alpha: float,
    attack_name: str,
):
    """Xử lý sự kiện cho Tab 1: Single Test."""
    img_bgr = _rgb_to_bgr(img_rgb)
    res = _run_pipeline(img_bgr, text, algo_name, int(num_bits), float(alpha), attack_name)

    metrics_df = pd.DataFrame(
        [
            {
                "Thuật toán": (
                    f"LSB ({int(num_bits)}-bit)"
                    if algo_name == "LSB"
                    else f"DWT-DCT (alpha={float(alpha):.0f}, repeat={dwt_dct.DEFAULT_REPEAT})"
                ),
                "Attack": attack_name,
                "PSNR sau nhúng (dB)": res["psnr_wm"],
                "SSIM sau nhúng": res["ssim_wm"],
                "BER (%)": res["ber"],
                "BPP đã nhúng": res["bpp"],
                "Sức chứa tối đa (bits)": res["max_cap"],
                "Runtime (ms)": res["runtime_ms"],
            }
        ]
    )

    return (
        img_rgb,
        _bgr_to_rgb(res["wm_bgr"]),
        _bgr_to_rgb(res["att_bgr"]),
        _bgr_to_rgb(res["diff_bgr"]),
        res["extracted_text"],
        metrics_df,
    )


def compare_handler(img_rgb: np.ndarray, text: str, attack_name: str):
    """Xử lý sự kiện cho Tab 2: Side-by-Side Comparison (LSB 1-bit vs. DWT-DCT tối ưu)."""
    img_bgr = _rgb_to_bgr(img_rgb)
    opt_alpha = dwt_dct.DEFAULT_ALPHA
    rep = dwt_dct.DEFAULT_REPEAT

    res_lsb = _run_pipeline(img_bgr, text, "LSB", 1, opt_alpha, attack_name)
    res_dwt = _run_pipeline(img_bgr, text, "DWT-DCT", 1, opt_alpha, attack_name)

    comp_df = pd.DataFrame(
        [
            {
                "Thuật toán": "Spatial: LSB (1-bit)",
                "PSNR sau nhúng (dB)": res_lsb["psnr_wm"],
                "SSIM sau nhúng": res_lsb["ssim_wm"],
                "BER sau Attack (%)": res_lsb["ber"],
                "Sức chứa tối đa (bits)": res_lsb["max_cap"],
                "Runtime (ms)": res_lsb["runtime_ms"],
            },
            {
                "Thuật toán": f"Frequency: DWT-DCT (alpha={int(opt_alpha)}, repeat={rep})",
                "PSNR sau nhúng (dB)": res_dwt["psnr_wm"],
                "SSIM sau nhúng": res_dwt["ssim_wm"],
                "BER sau Attack (%)": res_dwt["ber"],
                "Sức chứa tối đa (bits)": res_dwt["max_cap"],
                "Runtime (ms)": res_dwt["runtime_ms"],
            },
        ]
    )

    return (
        _bgr_to_rgb(res_lsb["wm_bgr"]),
        _bgr_to_rgb(res_lsb["diff_bgr"]),
        res_lsb["extracted_text"],
        _bgr_to_rgb(res_dwt["wm_bgr"]),
        _bgr_to_rgb(res_dwt["diff_bgr"]),
        res_dwt["extracted_text"],
        comp_df,
    )


def _toggle_param_sliders(algo_name: str):
    is_lsb = algo_name == "LSB"
    return gr.update(visible=is_lsb), gr.update(visible=not is_lsb)


def build_demo() -> gr.Blocks:
    """Khởi tạo giao diện Gradio gồm 2 Tab thực nghiệm."""
    default_img = str(SAMPLE_IMAGE_PATH) if SAMPLE_IMAGE_PATH.exists() else None

    with gr.Blocks(title="CS232 - Text-in-Image Watermarking") as demo:
        gr.Markdown(
            "## Thủy vân Văn bản Tiếng Việt trong Ảnh số (CS232)\n"
            "So sánh **Miền Không gian (LSB)** và **Miền Tần số (1-level Haar DWT + 8x8 DCT + Majority Voting)**."
        )

        with gr.Tabs():
            # TAB 1: SINGLE TEST
            with gr.Tab("Tab 1 – Single Test (Embed → Attack → Extract)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        in_img_1 = gr.Image(
                            type="numpy", label="Ảnh đầu vào", value=default_img
                        )
                        in_text_1 = gr.Textbox(
                            label="Chuỗi tiếng Việt cần nhúng (UTF-8)",
                            value=DEFAULT_TEXT,
                        )
                        in_algo_1 = gr.Radio(
                            choices=["LSB", "DWT-DCT"],
                            value="DWT-DCT",
                            label="Thuật toán",
                        )
                        in_bits_1 = gr.Slider(
                            minimum=1,
                            maximum=3,
                            step=1,
                            value=1,
                            visible=False,
                            label="Số bit LSB (num_bits)",
                        )
                        in_alpha_1 = gr.Slider(
                            minimum=5,
                            maximum=60,
                            step=1,
                            value=int(dwt_dct.DEFAULT_ALPHA),
                            visible=True,
                            label="Cường độ nhúng DWT-DCT (alpha)",
                        )
                        in_attack_1 = gr.Dropdown(
                            choices=ATTACK_NAMES,
                            value="JPEG Q=50",
                            label="Loại tấn công (Attack)",
                        )
                        btn_run_1 = gr.Button(
                            "Chạy: Embed → Attack → Extract", variant="primary"
                        )

                    with gr.Column(scale=2):
                        with gr.Row():
                            out_orig_1 = gr.Image(label="1. Ảnh gốc")
                            out_wm_1 = gr.Image(label="2. Ảnh sau nhúng")
                        with gr.Row():
                            out_att_1 = gr.Image(label="3. Ảnh sau Attack")
                            out_diff_1 = gr.Image(label="4. Difference Map (gain=20x)")
                        out_text_1 = gr.Textbox(
                            label="Chuỗi trích xuất được sau Attack", interactive=False
                        )
                        out_df_1 = gr.Dataframe(
                            label="Bảng chỉ số đánh giá", interactive=False
                        )

                in_algo_1.change(
                    fn=_toggle_param_sliders,
                    inputs=[in_algo_1],
                    outputs=[in_bits_1, in_alpha_1],
                )
                btn_run_1.click(
                    fn=single_test_handler,
                    inputs=[
                        in_img_1,
                        in_text_1,
                        in_algo_1,
                        in_bits_1,
                        in_alpha_1,
                        in_attack_1,
                    ],
                    outputs=[
                        out_orig_1,
                        out_wm_1,
                        out_att_1,
                        out_diff_1,
                        out_text_1,
                        out_df_1,
                    ],
                )

            # TAB 2: SIDE-BY-SIDE COMPARISON
            with gr.Tab("Tab 2 – Side-by-Side Comparison (LSB vs. DWT-DCT)"):
                with gr.Row():
                    in_img_2 = gr.Image(
                        type="numpy", label="Ảnh đầu vào", value=default_img, scale=1
                    )
                    with gr.Column(scale=1):
                        in_text_2 = gr.Textbox(
                            label="Chuỗi tiếng Việt cần nhúng (UTF-8)",
                            value=DEFAULT_TEXT,
                        )
                        in_attack_2 = gr.Dropdown(
                            choices=ATTACK_NAMES,
                            value="JPEG Q=50",
                            label="Chọn phép tấn công để so sánh",
                        )
                        btn_run_2 = gr.Button(
                            "So sánh đồng thời LSB (1-bit) vs. DWT-DCT",
                            variant="primary",
                        )

                out_df_2 = gr.Dataframe(
                    label="Bảng đối chiếu chỉ số cạnh nhau", interactive=False
                )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Spatial Domain: LSB (1-bit)")
                        out_lsb_txt = gr.Textbox(
                            label="Chuỗi trích xuất (LSB)", interactive=False
                        )
                        with gr.Row():
                            out_lsb_wm = gr.Image(label="Ảnh sau nhúng (LSB)")
                            out_lsb_diff = gr.Image(label="Difference Map LSB (20x)")

                    with gr.Column():
                        gr.Markdown(
                            f"### Frequency Domain: DWT-DCT (alpha={int(dwt_dct.DEFAULT_ALPHA)}, repeat={dwt_dct.DEFAULT_REPEAT})"
                        )
                        out_dwt_txt = gr.Textbox(
                            label="Chuỗi trích xuất (DWT-DCT)", interactive=False
                        )
                        with gr.Row():
                            out_dwt_wm = gr.Image(label="Ảnh sau nhúng (DWT-DCT)")
                            out_dwt_diff = gr.Image(label="Difference Map DWT-DCT (20x)")

                btn_run_2.click(
                    fn=compare_handler,
                    inputs=[in_img_2, in_text_2, in_attack_2],
                    outputs=[
                        out_lsb_wm,
                        out_lsb_diff,
                        out_lsb_txt,
                        out_dwt_wm,
                        out_dwt_diff,
                        out_dwt_txt,
                        out_df_2,
                    ],
                )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
