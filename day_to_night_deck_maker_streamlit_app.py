# Day‑to‑Night Deck Maker — Streamlit MVP
# -------------------------------------------------------------
# Features
# - Upload an image (render/site photo)
# - Generate 8–12 frames simulating dusk→night via exposure/gamma/saturation, cool→warm tint, vignette
# - Auto captions with tokens {time}, {index}, {note} + per‑slide notes
# - Optional title slide
# - Export multi‑page PDF maintaining aspect ratio
# - Thumbnail preview grid
#
# Quick start
#   pip install streamlit pillow numpy
#   streamlit run app.py
# -------------------------------------------------------------

import io
import math
from datetime import time
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st

# ----------------------------- UI CONFIG -----------------------------
st.set_page_config(
    page_title="Day‑to‑Night Deck Maker",
    page_icon="🌆",
    layout="wide",
)

# ----------------------------- HELPERS -----------------------------
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def ease_in_out(t: float) -> float:
    return 2 * t * t if t < 0.5 else -1 + (4 - 2 * t) * t


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def minutes_from_label(hhmm: str) -> int:
    try:
        hh, mm = hhmm.split(":")
        h = int(hh)
        m = int(mm)
        h = max(0, min(23, h))
        m = max(0, min(59, m))
        return h * 60 + m
    except Exception:
        return 19 * 60  # fallback 19:00


def label_from_minutes(mins: int) -> str:
    mins = mins % (24 * 60)
    hh = mins // 60
    mm = mins % 60
    ampm = "PM" if hh >= 12 else "AM"
    h12 = ((hh + 11) % 12) + 1
    return f"{h12}:{mm:02d} {ampm}"


def load_font(px: int) -> ImageFont.FreeTypeFont:
    """Try to load DejaVuSans; fallback to PIL default if not available."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", px)
    except Exception:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", px)
        except Exception:
            return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    line = ""
    for w in words:
        test = (line + " " + w).strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] > max_width and line:
            lines.append(line)
            line = w
        else:
            line = test
    if line:
        lines.append(line)
    return lines


def scale_image_keep_aspect(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img.copy()
    if w >= h:
        new_w = max_dim
        new_h = int(round(max_dim * h / w))
    else:
        new_h = max_dim
        new_w = int(round(max_dim * w / h))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def process_frame(
    base: Image.Image,
    exposure: float,
    gamma: float,
    saturation: float,
    tint_rgb: Tuple[float, float, float],
    vignette: float,
    caption: str,
    caption_box: bool,
) -> Image.Image:
    """Apply tone/tint/vignette and draw caption."""
    img = base.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0  # HxWx3

    # Exposure + Tint (multiplicative)
    arr *= exposure
    arr *= np.array(tint_rgb, dtype=np.float32)[None, None, :]

    # Gamma
    arr = clamp01(arr)
    if abs(gamma - 1.0) > 1e-3:
        arr = arr ** gamma

    # Saturation via lerp to luminance
    lum = np.tensordot(arr, LUMA, axes=([2], [0]))  # HxW
    lum = lum[..., None]
    arr = lum + (arr - lum) * saturation
    arr = clamp01(arr)

    # Vignette (radial)
    if vignette > 0:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        r_norm = r / (max(w, h) * 0.75)
        mask = np.clip(r_norm, 0.0, 1.0)
        mask = mask[..., None] * vignette
        arr *= (1.0 - mask)
        arr = clamp01(arr)

    out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB")

    # Caption overlay
    if caption and caption.strip():
        draw = ImageDraw.Draw(out, mode="RGBA")
        w, h = out.size
        pad = int(round(min(w, h) * 0.02))
        font_size = max(12, int(round(min(w, h) * 0.035)))
        font = load_font(font_size)
        lines = wrap_text(draw, caption, font, w - pad * 2)
        line_h = int(font_size * 1.25)
        block_h = len(lines) * line_h
        x0 = int(pad * 0.75)
        y0 = int(pad * 0.75)
        if caption_box:
            draw.rectangle(
                (x0, y0, w - x0, y0 + block_h + int(pad * 0.6)),
                fill=(0, 0, 0, int(0.45 * 255)),
            )
        y = y0
        for ln in lines:
            draw.text((x0 + int(pad * 0.5), y + int(pad * 0.3)), ln, font=font, fill=(255, 255, 255, 255))
            y += line_h

    return out


def build_title_slide(size: Tuple[int, int], title: str, subtitle: str) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (11, 11, 11))
    draw = ImageDraw.Draw(img)
    big = max(18, int(round(min(w, h) * 0.09)))
    small = max(12, int(round(min(w, h) * 0.04)))
    f_big = load_font(big)
    f_small = load_font(small)
    # Centered text
    t_bbox = draw.textbbox((0, 0), title, font=f_big)
    t_w = t_bbox[2] - t_bbox[0]
    t_h = t_bbox[3] - t_bbox[1]
    draw.text(((w - t_w) / 2, h / 2 - t_h * 0.8), title, font=f_big, fill=(255, 255, 255))
    if subtitle.strip():
        s_bbox = draw.textbbox((0, 0), subtitle, font=f_small)
        s_w = s_bbox[2] - s_bbox[0]
        draw.text(((w - s_w) / 2, h / 2 + small * 0.6), subtitle, font=f_small, fill=(225, 225, 225))
    return img


def make_pdf(images: List[Image.Image], filename: str) -> bytes:
    """Encode images list as a multi-page PDF in memory (RGB).
    All images should share the same size for predictable layout."""
    if not images:
        return b""
    buf = io.BytesIO()
    first, rest = images[0], images[1:]
    first.save(buf, format="PDF", save_all=True, append_images=rest)
    return buf.getvalue()


# ----------------------------- SIDEBAR -----------------------------
st.sidebar.header("Source Image")
uploaded = st.sidebar.file_uploader("Upload a render/photo", type=["png", "jpg", "jpeg", "webp", "tif", "tiff"])  # noqa: E501

with st.sidebar.expander("Sequence Settings", expanded=True):
    count = st.slider("Slides", 8, 12, 10, step=1)
    col_a, col_b = st.columns(2)
    with col_a:
        start_time = st.text_input("Start time (24h)", "18:30")
    with col_b:
        end_time = st.text_input("End time (24h)", "21:00")

with st.sidebar.expander("Look & Feel", expanded=True):
    exp_start = st.slider("Exposure (start)", 0.2, 2.0, 1.0, 0.01)
    exp_end = st.slider("Exposure (end)", 0.2, 2.0, 0.35, 0.01)
    gamma_start = st.slider("Gamma (start)", 0.7, 2.0, 1.0, 0.01)
    gamma_end = st.slider("Gamma (end)", 0.7, 2.0, 1.2, 0.01)
    sat_start = st.slider("Saturation (start)", 0.6, 1.4, 1.0, 0.01)
    sat_end = st.slider("Saturation (end)", 0.6, 1.4, 0.9, 0.01)
    vign_end = st.slider("Vignette at night", 0.0, 0.8, 0.35, 0.01)
    cool_to_warm = st.checkbox("Cool → Warm tint", value=True)
    caption_box = st.checkbox("Caption backdrop", value=True)

with st.sidebar.expander("Captions", expanded=True):
    base_caption = st.text_input("Template", "{time} — {note}")
    title_text = st.text_input("Title (optional)", "Day‑to‑Night Concept")
    subtitle_text = st.text_input("Subtitle (optional)", "Facade experience preview")

# ----------------------------- MAIN -----------------------------
st.title("Day‑to‑Night Deck Maker")
st.caption("Upload a render, tune dusk→night curves, export an 8–12 slide PDF.")

if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

# Load and normalize image
try:
    base_img = Image.open(uploaded)
    base_img = ImageOps.exif_transpose(base_img)
except Exception as e:
    st.error(f"Failed to open image: {e}")
    st.stop()

# Normalize size for processing and PDF consistency
landscape = base_img.width >= base_img.height
max_dim = 1600
scaled = scale_image_keep_aspect(base_img, max_dim)
base_w, base_h = scaled.size

# Compute timestamps
start_m = minutes_from_label(start_time)
end_m = minutes_from_label(end_time)
span = max(1, end_m - start_m)
mins_list = [int(round(start_m + (span * i) / (count - 1))) for i in range(count)]

# Notes per slide
default_note = "Façade lighting concept"
# Build a small form to edit notes quickly
st.subheader("Per‑slide notes")
with st.form("notes_form"):
    cols = st.columns(2)
    notes: List[str] = []
    for i in range(count):
        col = cols[i % 2]
        with col:
            notes.append(
                st.text_input(
                    f"Slide {i+1} note",
                    value=default_note,
                    key=f"note_{i}",
                    help="Used by {note} token in the caption template.",
                )
            )
    submitted = st.form_submit_button("Apply Notes")

# Build frames
frames: List[Image.Image] = []
thumbs: List[bytes] = []

for i in range(count):
    t = 0.0 if count == 1 else i / (count - 1)
    e = ease_in_out(t)

    exposure = (1 - e) * exp_start + e * exp_end
    gamma = (1 - e) * gamma_start + e * gamma_end
    saturation = (1 - e) * sat_start + e * sat_end

    if cool_to_warm:
        cool = np.array([0.96, 0.98, 1.04], dtype=np.float32)
        warm = np.array([1.04, 1.00, 0.94], dtype=np.float32)
        tint = tuple(((1 - e) * cool + e * warm).tolist())
    else:
        tint = (1.0, 1.0, 1.0)

    vignette = e * vign_end

    # Caption building
    cap = (
        base_caption.replace("{time}", label_from_minutes(mins_list[i]))
        .replace("{index}", str(i + 1))
        .replace("{note}", notes[i] if i < len(notes) else default_note)
    )

    frame_img = process_frame(
        scaled,
        exposure=exposure,
        gamma=gamma,
        saturation=saturation,
        tint_rgb=tint,
        vignette=vignette,
        caption=cap,
        caption_box=caption_box,
    )
    frames.append(frame_img)

    # Thumbnail bytes (JPEG)
    th = scale_image_keep_aspect(frame_img, 720)
    b = io.BytesIO()
    th.save(b, format="JPEG", quality=85)
    thumbs.append(b.getvalue())

# Preview grid
st.subheader("Preview")
cols = st.columns(3)
for idx, tb in enumerate(thumbs):
    with cols[idx % 3]:
        st.image(tb, caption=f"Slide {idx + 1} — {label_from_minutes(mins_list[idx])}", use_column_width=True)

# Title slide (optional)
include_title = bool(title_text.strip())
all_pages: List[Image.Image] = []
if include_title:
    all_pages.append(build_title_slide((base_w, base_h), title_text, subtitle_text))
all_pages.extend(frames)

# Export PDF button
st.subheader("Export")
pdf_bytes = make_pdf(all_pages, "day_to_night.pdf")
file_name = (title_text or "day-to-night").strip().replace(" ", "_").lower() + ".pdf"
st.download_button(
    label="Download Deck (PDF)",
    data=pdf_bytes,
    file_name=file_name,
    mime="application/pdf",
)

st.caption("Tip: Use unclipped renders for more natural exposure rolloff. This is a visual aid, not a physically accurate simulation.")
