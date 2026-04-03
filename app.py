import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io

from skimage.segmentation import felzenszwalb, mark_boundaries
from skimage.util import img_as_float
from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

st.set_page_config(page_title="Paint Reference", page_icon="🎨", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Playfair+Display:wght@400;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Mono', monospace; }
h1, h2, h3 { font-family: 'Playfair Display', serif; }
.stApp { background-color: #f5f0e8; color: #1a1a1a; }
section[data-testid="stSidebar"] { background-color: #1a1a1a; color: #f5f0e8; }
section[data-testid="stSidebar"] * { color: #f5f0e8 !important; }
section[data-testid="stSidebar"] .stSlider > div > div > div { background-color: #c8a96e !important; }
section[data-testid="stSidebar"] label {
    color: #c8a96e !important; font-size: 0.75rem;
    letter-spacing: 0.1em; text-transform: uppercase;
}
.stButton > button {
    background-color: #1a1a1a; color: #f5f0e8; border: none;
    font-family: 'DM Mono', monospace; letter-spacing: 0.05em;
    padding: 0.5rem 1.5rem; transition: background 0.2s;
}
.stButton > button:hover { background-color: #c8a96e; color: #1a1a1a; }
.upload-hint { font-family: 'DM Mono', monospace; font-size: 0.8rem; color: #666; letter-spacing: 0.05em; }
div[data-testid="stImage"] img { border-radius: 2px; box-shadow: 4px 4px 20px rgba(0,0,0,0.15); }
hr { border-color: #c8a96e; opacity: 0.4; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def perceived_lum(rgb_01):
    """Perceived luminance, input shape (..., 3) in 0-1."""
    return 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]

def to_grey(arr):
    lum = perceived_lum(arr)
    return np.stack([lum, lum, lum], axis=-1)

def img_to_png_bytes(arr, greyscale=False):
    arr = np.clip(arr, 0, 1)
    if greyscale:
        arr = to_grey(arr)
    buf = io.BytesIO()
    Image.fromarray((arr * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()

def collapse_close_swatches(colours_255, min_delta_e=8.0):
    """Remove swatches perceptually too close to their dark→light neighbour."""
    if len(colours_255) <= 2 or min_delta_e <= 0:
        return colours_255
    # rgb2lab expects (H, W, 3) float 0-1
    lab = rgb2lab(colours_255.reshape(1, -1, 3) / 255.0)[0]
    kept = [colours_255[0]]
    kept_lab = [lab[0]]
    for i in range(1, len(colours_255)):
        diff = np.sqrt(np.sum((lab[i] - kept_lab[-1]) ** 2))
        if diff >= min_delta_e:
            kept.append(colours_255[i])
            kept_lab.append(lab[i])
    return np.array(kept)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Paint Reference")
    st.markdown("---")

    st.markdown("#### Image")
    contrast = st.slider("Contrast", 0.5, 3.0, 1.0, 0.05,
        help="Boost contrast before processing. Useful for flat or foggy shots.")
    show_greyscale = st.toggle("Greyscale view", value=False,
        help="Strip colour — brutal value check.")

    st.markdown("#### Segmentation")
    fz_scale = st.slider("Scale (coarseness)", 20, 600, 180, 10,
        help="Higher = larger segments. Keep low for most uses.")
    fz_min_size = st.slider("Min segment size (px)", 10, 400, 80, 10,
        help="Fragments smaller than this merge into neighbours.")
    sigma = st.slider("Pre-blur (σ)", 0.0, 5.0, 0.8, 0.1,
        help="Smooths noise before segmentation.")

    st.markdown("#### Palette")
    n_groups = st.slider("Colour groups (tree cut)", 1, 10, 3,
        help="Cut the colour tree into N groups — each becomes one value string row.")
    steps_per_group = st.slider("Steps per group", 4, 14, 10,
        help="Max swatches per value string. Close neighbours collapsed automatically.")
    min_delta_e = st.slider("Collapse threshold (ΔE)", 0, 25, 8,
        help="Swatches closer than this are merged. 0 = no collapsing.")

    st.markdown("#### Display")
    show_boundaries = st.toggle("Show tile edges", value=True)
    show_original   = st.toggle("Show original", value=True)

    st.markdown("---")
    st.markdown("<span style='font-size:0.7rem;opacity:0.5;'>right-click any image → save</span>",
                unsafe_allow_html=True)


# ── Upload ────────────────────────────────────────────────────────────────────

st.markdown("# 🎨 Paint Reference Simplifier")
st.markdown("<p class='upload-hint'>drop a reference · adjust parameters · right-click to save</p>",
            unsafe_allow_html=True)

uploaded = st.file_uploader("Drop image", type=["jpg","jpeg","png","webp","tif","tiff"],
                             label_visibility="collapsed")

if uploaded is None:
    st.markdown("---")
    st.info("Upload a reference image to get started.")
    st.stop()


# ── Load & preprocess ─────────────────────────────────────────────────────────

pil_img = Image.open(uploaded).convert("RGB")
MAX_DIM = 1200
w, h = pil_img.size
if max(w, h) > MAX_DIM:
    sc = MAX_DIM / max(w, h)
    pil_img = pil_img.resize((int(w * sc), int(h * sc)), Image.LANCZOS)

if contrast != 1.0:
    pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)

img = img_as_float(np.array(pil_img))


# ── Segmentation ──────────────────────────────────────────────────────────────

with st.spinner("Segmenting…"):
    segments = felzenszwalb(img, scale=fz_scale, sigma=sigma, min_size=fz_min_size)

seg_ids = np.unique(segments)
actual_segments = len(seg_ids)

# Mean colour per segment
averaged = np.zeros_like(img)
seg_colours = np.zeros((len(seg_ids), 3))
for i, sv in enumerate(seg_ids):
    mask = segments == sv
    mc = img[mask].mean(axis=0)
    averaged[mask] = mc
    seg_colours[i] = mc


# ── Hierarchical clustering in Lab space ──────────────────────────────────────

with st.spinner("Building colour tree…"):
    seg_lab = rgb2lab(seg_colours.reshape(1, -1, 3))[0]   # (N_segs, 3) Lab
    Z = linkage(seg_lab, method="ward")
    group_labels = fcluster(Z, t=n_groups, criterion="maxclust")  # 1-indexed

    # Map segments → groups on the image
    group_map = np.zeros(segments.shape, dtype=int)
    for i, sv in enumerate(seg_ids):
        group_map[segments == sv] = group_labels[i]

    # Per-group mean colour for the grouped view
    quantised = np.zeros_like(img)
    for g in range(1, n_groups + 1):
        mask = group_map == g
        if mask.any():
            quantised[mask] = img[mask].mean(axis=0)


# ── Boundary overlays ─────────────────────────────────────────────────────────

if show_boundaries:
    tiled             = mark_boundaries(averaged,  segments,  color=(0.1, 0.1, 0.1), mode="thin")
    quantised_display = mark_boundaries(quantised, group_map, color=(0.05, 0.05, 0.05), mode="thick")
else:
    tiled             = averaged
    quantised_display = quantised

def show(arr):
    arr = np.clip(arr, 0, 1)
    return to_grey(arr) if show_greyscale else arr


# ── Image panels ──────────────────────────────────────────────────────────────

st.caption(f"↳ {actual_segments} segments · {n_groups} colour groups")

if show_original:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Original**")
        st.image(show(img), use_container_width=True, clamp=True)
    with c2:
        st.markdown(f"**Tiled** · {actual_segments} segments")
        st.image(show(tiled), use_container_width=True, clamp=True)
    with c3:
        st.markdown(f"**Grouped** · {n_groups} groups")
        st.image(show(quantised_display), use_container_width=True, clamp=True)
else:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Tiled** · {actual_segments} segments")
        st.image(show(tiled), use_container_width=True, clamp=True)
    with c2:
        st.markdown(f"**Grouped** · {n_groups} groups")
        st.image(show(quantised_display), use_container_width=True, clamp=True)


# ── Dendrogram ────────────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("Colour tree — use to find natural group cuts", expanded=False):
    st.caption(
        "Each leaf is a segment, branches merge by colour similarity (Ward/Lab). "
        "The gold dashed line shows your current cut. Tall gaps = natural breaks in the image's colour structure."
    )
    fig_d, ax_d = plt.subplots(figsize=(min(actual_segments * 0.12 + 2, 22), 4))
    fig_d.patch.set_facecolor("#f5f0e8")
    ax_d.set_facecolor("#f5f0e8")

    dendrogram(Z, ax=ax_d, no_labels=True,
               color_threshold=Z[-(n_groups - 1), 2] if n_groups > 1 else 0,
               above_threshold_color="#aaaaaa")

    if n_groups > 1:
        cut_h = Z[-(n_groups - 1), 2]
        ax_d.axhline(cut_h, color="#c8a96e", linewidth=1.5, linestyle="--",
                     label=f"cut → {n_groups} groups")
        ax_d.legend(fontsize=8, loc="upper right")

    ax_d.set_ylabel("Ward distance", fontsize=8, fontfamily="monospace")
    ax_d.tick_params(labelsize=7)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_d, use_container_width=True)
    plt.close(fig_d)


# ── Value string palette ──────────────────────────────────────────────────────

st.markdown("---")
st.markdown("#### Mixing palette — value strings by group")
st.caption("Each row = one subject area. Sorted shadow → light. Close swatches collapsed by ΔE.")

MAX_SW = steps_per_group  # max swatches per row

# Pre-compute swatches for each group
group_swatches = {}
for g in range(1, n_groups + 1):
    mask = group_map == g
    if not mask.any():
        group_swatches[g] = np.array([[128, 128, 128]])
        continue
    pixels = img[mask]
    if len(pixels) > 60000:
        idx = np.random.default_rng(42).choice(len(pixels), 60000, replace=False)
        pixels = pixels[idx]
    k = max(2, min(steps_per_group, len(pixels)))
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    km.fit(pixels)
    centres_255 = (km.cluster_centers_ * 255).astype(np.uint8)
    # Sort dark → light
    lum_order = np.argsort(perceived_lum(centres_255 / 255.0))
    centres_sorted = centres_255[lum_order]
    # Collapse close neighbours
    centres_sorted = collapse_close_swatches(centres_sorted, min_delta_e=min_delta_e)
    group_swatches[g] = centres_sorted

# Draw palette figure
GUTTER = 0.7   # width ratio of label column
fig_p, axes = plt.subplots(
    n_groups, MAX_SW + 1,
    figsize=((MAX_SW + 1) * 0.95, n_groups * 1.15),
    gridspec_kw={"width_ratios": [GUTTER] + [1] * MAX_SW},
)
fig_p.patch.set_facecolor("#f5f0e8")

if n_groups == 1:
    axes = axes[np.newaxis, :]

for g in range(1, n_groups + 1):
    row = axes[g - 1]
    swatches = group_swatches[g]

    # Label gutter
    row[0].text(0.92, 0.5, f"Group {g}",
                ha="right", va="center", fontsize=8,
                fontfamily="monospace", color="#1a1a1a",
                fontweight="bold", transform=row[0].transAxes)
    row[0].axis("off")

    n_sw = len(swatches)
    for j, c in enumerate(swatches):
        ax = row[j + 1]
        cf = c / 255.0
        lv = int(perceived_lum(cf.reshape(1, 3))[0] * 100)
        r_, g_, b_ = int(c[0]), int(c[1]), int(c[2])

        ax.add_patch(mpatches.Rectangle((0, 0.22), 1, 0.78, color=cf, transform=ax.transAxes))
        ax.text(0.5, 0.13, f"#{r_:02x}{g_:02x}{b_:02x}",
                ha="center", va="bottom", fontsize=5.5,
                fontfamily="monospace", color="#111", transform=ax.transAxes)
        ax.text(0.5, 0.02, f"L{lv}",
                ha="center", va="bottom", fontsize=5,
                fontfamily="monospace", color="#555", transform=ax.transAxes)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Blank unused slots
    for j in range(n_sw + 1, MAX_SW + 1):
        row[j].axis("off")

plt.tight_layout(pad=0.3, h_pad=0.6)
st.pyplot(fig_p, use_container_width=True)
plt.close(fig_p)


# ── Downloads ─────────────────────────────────────────────────────────────────

st.markdown("---")
d1, d2, d3 = st.columns(3)
with d1:
    st.download_button("⬇ Tiled",
        data=img_to_png_bytes(tiled, greyscale=show_greyscale),
        file_name="paint_ref_tiled.png", mime="image/png")
with d2:
    st.download_button("⬇ Grouped",
        data=img_to_png_bytes(quantised_display, greyscale=show_greyscale),
        file_name="paint_ref_grouped.png", mime="image/png")
with d3:
    st.download_button("⬇ Greyscale grouped",
        data=img_to_png_bytes(quantised_display, greyscale=True),
        file_name="paint_ref_grey.png", mime="image/png")
