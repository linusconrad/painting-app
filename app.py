import streamlit as st
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io

from skimage.segmentation import felzenszwalb, mark_boundaries
from skimage.util import img_as_float
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Paint Reference",
    page_icon="🎨",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Playfair+Display:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif;
}

.stApp {
    background-color: #f5f0e8;
    color: #1a1a1a;
}

section[data-testid="stSidebar"] {
    background-color: #1a1a1a;
    color: #f5f0e8;
}

section[data-testid="stSidebar"] * {
    color: #f5f0e8 !important;
}

section[data-testid="stSidebar"] .stSlider > div > div > div {
    background-color: #c8a96e !important;
}

section[data-testid="stSidebar"] label {
    color: #c8a96e !important;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.stButton > button {
    background-color: #1a1a1a;
    color: #f5f0e8;
    border: none;
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.05em;
    padding: 0.5rem 1.5rem;
    transition: background 0.2s;
}

.stButton > button:hover {
    background-color: #c8a96e;
    color: #1a1a1a;
}

.palette-swatch {
    display: inline-block;
    width: 48px;
    height: 48px;
    border-radius: 2px;
    margin: 4px;
    border: 1px solid rgba(0,0,0,0.15);
}

.upload-hint {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #666;
    letter-spacing: 0.05em;
}

div[data-testid="stImage"] img {
    border-radius: 2px;
    box-shadow: 4px 4px 20px rgba(0,0,0,0.15);
}

hr {
    border-color: #c8a96e;
    opacity: 0.4;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Paint Reference")
    st.markdown("---")

    st.markdown("#### Segmentation")
    fz_scale = st.slider(
        "Scale (coarseness)",
        min_value=20, max_value=600, value=180, step=10,
        help="Higher = fewer, larger segments. Detail-rich areas stay fine regardless."
    )
    fz_min_size = st.slider(
        "Min segment size (px)",
        min_value=10, max_value=400, value=80, step=10,
        help="Fragments smaller than this are merged into neighbours. Raise to suppress noise."
    )
    sigma = st.slider(
        "Pre-blur (σ)",
        min_value=0.0, max_value=5.0, value=0.8, step=0.1,
        help="Gaussian blur before segmentation. Smooths noise without losing edges."
    )

    st.markdown("#### Palette")
    n_values = st.slider(
        "Mixing colours",
        min_value=2, max_value=12, value=6,
        help="Number of paint mixes in your palette."
    )

    st.markdown("#### Display")
    show_boundaries = st.toggle("Show tile edges", value=True)
    show_original = st.toggle("Show original alongside", value=True)

    st.markdown("---")
    st.markdown(
        "<span style='font-size:0.7rem;opacity:0.5;'>right-click any image → save</span>",
        unsafe_allow_html=True
    )


# ── Main ─────────────────────────────────────────────────────────────────────

st.markdown("# 🎨 Paint Reference Simplifier")
st.markdown(
    "<p class='upload-hint'>drop a reference photo · adjust parameters · right-click to save</p>",
    unsafe_allow_html=True
)

uploaded = st.file_uploader(
    "Drop your reference image here",
    type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown("---")
    st.info("Upload a reference image to get started.")
    st.stop()

# ── Process ───────────────────────────────────────────────────────────────────

pil_img = Image.open(uploaded).convert("RGB")

# Downsample large images for speed
MAX_DIM = 1200
w, h = pil_img.size
if max(w, h) > MAX_DIM:
    scale = MAX_DIM / max(w, h)
    pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

img = img_as_float(np.array(pil_img))

with st.spinner("Segmenting…"):
    segments = felzenszwalb(
        img,
        scale=fz_scale,
        sigma=sigma,
        min_size=fz_min_size,
    )

# Average colour per segment
averaged = np.zeros_like(img)
for seg_val in np.unique(segments):
    mask = segments == seg_val
    averaged[mask] = img[mask].mean(axis=0)

with st.spinner("Building palette…"):
    pixels = averaged.reshape(-1, 3).astype(np.float32)
    km = KMeans(n_clusters=n_values, n_init="auto", random_state=42)
    km.fit(pixels)
    labels = km.labels_
    centroids = km.cluster_centers_

    quantised = centroids[labels].reshape(img.shape)
    quantised = np.clip(quantised, 0, 1)

# Boundary overlay
if show_boundaries:
    tiled = mark_boundaries(averaged, segments, color=(0.1, 0.1, 0.1), mode="thin")
    quantised_bounded = mark_boundaries(quantised, segments, color=(0.1, 0.1, 0.1), mode="thin")
else:
    tiled = averaged
    quantised_bounded = quantised

# ── Layout ────────────────────────────────────────────────────────────────────

actual_segments = len(np.unique(segments))
st.caption(f"↳ {actual_segments} segments found — steered by content, not a fixed count")

if show_original:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Original**")
        st.image(pil_img, use_container_width=True)
    with col2:
        st.markdown(f"**Tiled** · {actual_segments} segments")
        st.image(tiled, use_container_width=True, clamp=True)
    with col3:
        st.markdown(f"**Quantised** · {n_values} mixes")
        st.image(quantised_bounded, use_container_width=True, clamp=True)
else:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Tiled** · {actual_segments} segments")
        st.image(tiled, use_container_width=True, clamp=True)
    with col2:
        st.markdown(f"**Quantised** · {n_values} mixes")
        st.image(quantised_bounded, use_container_width=True, clamp=True)

# ── Palette swatches ──────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Mixing palette")

# Sort centroids by perceived luminance for a logical value string
luminance = 0.299 * centroids[:, 0] + 0.587 * centroids[:, 1] + 0.114 * centroids[:, 2]
sort_idx = np.argsort(luminance)
sorted_centroids = centroids[sort_idx]

fig, ax = plt.subplots(1, n_values, figsize=(n_values * 1.2, 1.5))
fig.patch.set_facecolor("#f5f0e8")

if n_values == 1:
    ax = [ax]

for i, c in enumerate(sorted_centroids):
    r, g, b = int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)
    ax[i].add_patch(mpatches.Rectangle((0, 0.25), 1, 0.75, color=c, transform=ax[i].transAxes))
    ax[i].set_xlim(0, 1)
    ax[i].set_ylim(0, 1)
    ax[i].axis("off")
    ax[i].text(
        0.5, 0.1,
        f"#{r:02x}{g:02x}{b:02x}",
        ha="center", va="bottom",
        fontsize=7,
        fontfamily="monospace",
        color="#1a1a1a",
        transform=ax[i].transAxes,
    )

plt.tight_layout(pad=0.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Print values as text too
cols = st.columns(n_values)
for i, (c, col) in enumerate(zip(sorted_centroids, cols)):
    r, g, b = int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)
    lum = int(luminance[sort_idx[i]] * 100)
    col.markdown(
        f"<div style='font-size:0.7rem;font-family:monospace;text-align:center'>"
        f"Mix {i+1}<br>#{r:02x}{g:02x}{b:02x}<br>"
        f"<span style='opacity:0.5'>L {lum}%</span></div>",
        unsafe_allow_html=True,
    )

# ── Download ──────────────────────────────────────────────────────────────────

st.markdown("---")

def img_to_bytes(arr):
    arr_uint8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return buf.getvalue()

dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "⬇ Download tiled",
        data=img_to_bytes(tiled),
        file_name="paint_ref_tiled.png",
        mime="image/png",
    )
with dl2:
    st.download_button(
        "⬇ Download quantised",
        data=img_to_bytes(quantised_bounded),
        file_name="paint_ref_quantised.png",
        mime="image/png",
    )
