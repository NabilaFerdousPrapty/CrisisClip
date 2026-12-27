"""
Crisis-CLIP Streamlit demo.

Pipeline:
  1. User uploads an image + enters social-media-style text.
  2. Informativeness model gates the rest of the pipeline (overridable in the sidebar).
  3. If informative: humanitarian-category (5-class) and damage-severity
     (3-class) models run, each with Grad-CAM + text-token XAI.

Run with:
    streamlit run app.py
"""

import base64
import gc
import html
import io
import os
import re
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPProcessor

from models import (
    CLIP_MODEL_ID,
    MAX_TEXT_LEN,
    INFORMATIVE_LABELS,
    HUMANITARIAN_LABELS,
    DAMAGE_LABELS,
    load_informativeness_model,
    load_humanitarian_model,
    load_damage_model,
)
from xai import compute_explanations, overlay_saliency
import style


APP_DIR = Path(__file__).resolve().parent


def clean_social_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"@\w+", " ", text)                    # mentions
    text = re.sub(r"#(\w+)", r"\1", text)                # hashtags -> words
    text = re.sub(r"\brt\b", " ", text)                  # retweet prefix
    text = re.sub(r"[^a-z0-9\s\.\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Checkpoint configuration
# ---------------------------------------------------------------------------

HF_REPO_ID_DEFAULT = "nabila-prapty/disaster-classification-models"
HF_REVISION_DEFAULT = "main"

HF_CHECKPOINT_FILES = {
    "informativeness": "checkpoints/best_informativeness_lora.pth",
    "humanitarian": "checkpoints/best_humanitarian_enhanced_lora.pth",
    "damage": "checkpoints/best_damage_model.pth",
}

LOCAL_CHECKPOINT_DEFAULTS = {
    "informativeness": "checkpoints/best_informativeness_lora.pth",
    "humanitarian": "checkpoints/best_humanitarian_enhanced_lora.pth",
    "damage": "checkpoints/best_damage_model.pth",
}

CHECKPOINT_SOURCE_OPTIONS = (
    "Automatic: local first, then Hugging Face",
    "Hugging Face first, then local",
    "Local files only",
    "Hugging Face only",
)


def get_hf_token():
    """Return an optional Hugging Face token without breaking app startup."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        return token.strip()

    try:
        token = st.secrets.get("HF_TOKEN", None)
    except Exception:
        token = None

    return str(token).strip() if token else None


def resolve_checkpoint(local_path, repo_id, hub_filename, revision, source_mode, token=None):
    """Return (filesystem path, source description) for one checkpoint."""
    local_path = (local_path or "").strip()
    repo_id = (repo_id or "").strip()
    hub_filename = (hub_filename or "").strip()
    revision = (revision or HF_REVISION_DEFAULT).strip()

    if local_path:
        local_candidate = Path(local_path).expanduser()
        if not local_candidate.is_absolute():
            local_candidate = APP_DIR / local_candidate
    else:
        local_candidate = None
    local_exists = bool(local_candidate and local_candidate.is_file())

    def use_local():
        if not local_candidate:
            raise FileNotFoundError("No local checkpoint path was provided.")
        if not local_candidate.is_file():
            raise FileNotFoundError(f"Local checkpoint does not exist: {local_candidate}")
        return str(local_candidate.resolve()), f"Local file: {local_candidate}"

    def use_hub():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "The package `huggingface-hub` is missing. Add it to requirements.txt."
            ) from exc

        if not repo_id:
            raise ValueError("The Hugging Face repository ID is empty.")
        if not hub_filename:
            raise ValueError("The Hugging Face checkpoint filename is empty.")

        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=hub_filename,
            repo_type="model",
            revision=revision,
            token=token or None,
        )
        return (
            str(Path(downloaded_path)),
            f"Hugging Face: {repo_id}/{hub_filename} @ {revision}",
        )

    if source_mode == "Local files only":
        return use_local()

    if source_mode == "Hugging Face only":
        return use_hub()

    if source_mode == "Hugging Face first, then local":
        try:
            return use_hub()
        except Exception as hub_error:
            if local_exists:
                return use_local()
            raise RuntimeError(
                "Could not download the checkpoint from Hugging Face and no "
                f"valid local fallback exists. Hub error: {hub_error}"
            ) from hub_error

    # Automatic: local first, otherwise Hub.
    if local_exists:
        return use_local()

    try:
        return use_hub()
    except Exception as hub_error:
        raise RuntimeError(
            f"Local checkpoint was not found at '{local_path}', and the Hub "
            f"download failed for '{repo_id}/{hub_filename}' at revision "
            f"'{revision}'. Hub error: {hub_error}"
        ) from hub_error


def resolve_checkpoint_or_stop(stage_name, local_path, repo_id, hub_filename,
                               revision, source_mode, token):
    """Resolve a checkpoint and show a clear Streamlit error on failure."""
    try:
        resolved_path, source_description = resolve_checkpoint(
            local_path=local_path,
            repo_id=repo_id,
            hub_filename=hub_filename,
            revision=revision,
            source_mode=source_mode,
            token=token,
        )
    except Exception as exc:
        st.error(f"Could not resolve the {stage_name} checkpoint: {exc}")
        st.stop()

    st.caption(f"{stage_name} checkpoint source: {source_description}")
    return resolved_path


st.set_page_config(
    page_title="CrisisCLIP-X | Explainable Disaster AI",
    layout="wide",
    page_icon="🛰️"
)
st.markdown(style.CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Image display (embedded in the page, so no temporary media URL is needed)
# ---------------------------------------------------------------------------

def show_image(container, image, caption="", width=None, fmt="JPEG"):
    img = image.copy()
    img.thumbnail((1600, 1600))
    if fmt == "JPEG":
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format=fmt)
    data = base64.b64encode(buf.getvalue()).decode()

    size = f"width:{width}px;max-width:100%;" if width else "width:100%;"
    container.markdown(
        f'<figure style="margin:0 0 1rem 0;{size}">'
        f'<img src="data:image/{fmt.lower()};base64,{data}" style="width:100%;">'
        f'<figcaption style="text-align:center;color:#8A93A6;">'
        f'{html.escape(caption)}</figcaption></figure>',
        unsafe_allow_html=True,
    )


def show_figure(container, fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    show_image(container, Image.open(buf), fmt="PNG")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading CLIP processor...")
def get_processor():
    return CLIPProcessor.from_pretrained(CLIP_MODEL_ID)


# Full CLIP models are deliberately not cached: each stage is loaded, used and
# released so three backbones never sit in RAM together.
def get_informativeness_model(ckpt_path, device):
    with st.spinner("Loading informativeness model..."):
        return load_informativeness_model(ckpt_path, device)


def get_humanitarian_model(ckpt_path, device):
    with st.spinner("Loading humanitarian-category model..."):
        return load_humanitarian_model(ckpt_path, device)


def get_damage_model(ckpt_path, device):
    with st.spinner("Loading damage-severity model..."):
        return load_damage_model(ckpt_path, device)


def release_model(model):
    """Release one stage model before loading the next CLIP backbone."""
    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.markdown("## Model checkpoints")

checkpoint_source_mode = st.sidebar.selectbox(
    "Checkpoint source",
    CHECKPOINT_SOURCE_OPTIONS,
    index=0,
    help=(
        "Automatic mode keeps your local checkpoint paths and downloads from "
        "Hugging Face only when a local file is unavailable."
    ),
)

hf_repo_id = st.sidebar.text_input("Hugging Face repository", HF_REPO_ID_DEFAULT)
hf_revision = st.sidebar.text_input(
    "Hugging Face revision",
    HF_REVISION_DEFAULT,
    help="Use a branch, tag, or full commit hash. 'main' uses the latest main revision.",
)

st.sidebar.markdown("### Local fallback paths")
info_ckpt = st.sidebar.text_input(
    "Informativeness local .pth", LOCAL_CHECKPOINT_DEFAULTS["informativeness"]
)
human_ckpt = st.sidebar.text_input(
    "Humanitarian local .pth", LOCAL_CHECKPOINT_DEFAULTS["humanitarian"]
)
damage_ckpt = st.sidebar.text_input(
    "Damage severity local .pth", LOCAL_CHECKPOINT_DEFAULTS["damage"]
)

st.sidebar.markdown("### Hugging Face files")
st.sidebar.code("\n".join(HF_CHECKPOINT_FILES.values()), language=None)

hf_token = get_hf_token()
if hf_token:
    st.sidebar.caption("HF_TOKEN detected for authenticated Hub access.")
else:
    st.sidebar.caption("No HF_TOKEN detected. Public repositories work without one.")

st.sidebar.markdown("## Options")
force_continue = st.sidebar.checkbox(
    "Always run humanitarian/damage models (ignore informativeness gate)", value=False
)
show_xai = st.sidebar.checkbox("Show Grad-CAM + token importance", value=True)

st.sidebar.caption(
    "Local paths remain editable. In Automatic mode, an existing local file "
    "is used first; otherwise the matching checkpoint is downloaded from the "
    "Hugging Face Hub and reused from its local cache."
)

device = get_device()
st.sidebar.markdown(f'<span class="cc-latency">Device: {device}</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header and inputs
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="cc-eyebrow" style="color:#8A93A6;">
    CRISISCLIP-X · EXPLAINABLE MULTIMODAL DISASTER INTELLIGENCE
    </div>

    <h1 style="margin-top:0;">
    Transforming Disaster Posts into Actionable Information
    </h1>

    <p style="color:#8A93A6; max-width:720px; margin-top:-0.5rem;">
    During disasters, social media provides rapid information but contains
    large amounts of irrelevant content. CrisisCLIP-X analyzes both images
    and text to identify informative posts, classify humanitarian relevance,
    estimate damage severity, and explain decisions using visual and textual
    evidence.
    </p>
    """,
    unsafe_allow_html=True,
)

col_input1, col_input2 = st.columns([1, 1])
with col_input1:
    uploaded_image = st.file_uploader(
        "Upload Disaster Image (Visual Evidence)",
        type=["jpg", "jpeg", "png"]
    )
with col_input2:
    text_input = st.text_area(
        "Social Media Text (Contextual Evidence)",
        height=150,
        placeholder="Example: Streets flooded near downtown, several homes damaged."
    )
run_button = st.button(
    "Generate Disaster Intelligence Report",
    type="primary",
    use_container_width=True
)
st.markdown(
    """
### CrisisCLIP-X Decision Pipeline

**Step 1 — Information Filtering**  
Detect whether the social media post contains useful disaster-related information.

**Step 2 — Humanitarian Understanding**  
Identify affected individuals, infrastructure damage, rescue activities, or irrelevant content.

**Step 3 — Damage Assessment**  
Estimate disaster severity from combined image and text evidence.

**Step 4 — Explainable Prediction**  
Highlight important image regions and words responsible for the decision.
"""
)


# ---------------------------------------------------------------------------
# Prediction and explanation helpers
# ---------------------------------------------------------------------------

def predict(model, ids, mask, pix):
    with torch.no_grad():
        logits = model(ids.unsqueeze(0).to(device), mask.unsqueeze(0).to(device), pix.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze(0)
    pred = int(probs.argmax())
    return pred, probs


def compute_word_occlusion_support(model, tokenizer, text, ids, mask, pix,
                                   target_class, batch_size=16):
    """
    Leave-one-word-out: a positive score means the target logit falls when the
    word is removed, so the word was supporting the prediction.
    """
    matches = list(re.finditer(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()))
    if not matches:
        return [], np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    words = [m.group(0) for m in matches]
    ablated_texts = [
        re.sub(r"\s+", " ", (text[:m.start()] + " " + text[m.end():])).strip()
        for m in matches
    ]

    with torch.no_grad():
        base_logit = model(
            ids.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
            pix.unsqueeze(0).to(device),
        )[0, target_class]

        ablated_logits = []
        for start in range(0, len(ablated_texts), batch_size):
            text_batch = ablated_texts[start:start + batch_size]
            encoded = tokenizer(
                text_batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=MAX_TEXT_LEN,
            )
            batch_ids = encoded["input_ids"].to(device)
            batch_mask = encoded["attention_mask"].to(device)
            batch_pix = pix.unsqueeze(0).repeat(len(text_batch), 1, 1, 1).to(device)
            batch_logits = model(batch_ids, batch_mask, batch_pix)[:, target_class]
            ablated_logits.append(batch_logits.detach().cpu())

    effects = (base_logit.detach().cpu() - torch.cat(ablated_logits)).numpy()
    positive = np.clip(effects, 0.0, None)

    # Drop effects below 10% of the strongest one (noise).
    if positive.size and positive.max() > 1e-8:
        positive[positive < 0.10 * positive.max()] = 0.0
        normalized = positive / (positive.max() + 1e-8)
    else:
        normalized = np.zeros_like(positive)

    return words, normalized.astype(np.float32), effects.astype(np.float32)


def format_token_label(tok, width=7):
    """Strip the CLIP `</w>` marker and wrap long tokens onto two lines."""
    clean = tok.replace("</w>", "")
    if not clean:
        return tok
    wrapped = textwrap.wrap(clean, width=width, break_long_words=True)
    return "\n".join(wrapped[:2]) if wrapped else clean


def show_probs(labels_map, probs):
    """Gradient bars, sorted high to low."""
    order = np.argsort(-probs)
    rows = [(labels_map[idx], float(probs[idx])) for idx in order]
    colors = []
    for _, p in rows:
        rgba = style.BEACON_CMAP(0.15 + 0.7 * p)
        colors.append("#%02X%02X%02X" % tuple(int(c * 255) for c in rgba[:3]))
    st.markdown(style.render_prob_bars(rows, colors), unsafe_allow_html=True)


def plot_token_beeswarm(tokens, contrib_per_dim, activation_per_dim, max_tokens=10):
    """
    SHAP-beeswarm-style plot for one prediction. Each row is a token, each dot
    one embedding dimension's Gradient x Input contribution. The x-axis is
    limited to the 2nd-98th percentile so outliers don't flatten the plot.
    """
    total_abs = np.abs(contrib_per_dim).sum(axis=1)
    order = np.argsort(-total_abs)[:max_tokens]
    order = order[::-1]  # most important token on top

    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.45 * len(order))))
    norm = plt.Normalize(vmin=np.percentile(activation_per_dim, 5), vmax=np.percentile(activation_per_dim, 95))
    cmap = style.BEACON_CMAP

    rng = np.random.default_rng(0)
    plotted_x = []
    for row, tok_idx in enumerate(order):
        x = contrib_per_dim[tok_idx]
        c = activation_per_dim[tok_idx]
        jitter = rng.uniform(-0.35, 0.35, size=len(x))
        ax.scatter(x, np.full_like(x, row) + jitter, c=c, cmap=cmap, norm=norm, s=12, alpha=0.75, linewidths=0)
        plotted_x.append(x)

    all_plotted_x = np.concatenate(plotted_x) if plotted_x else np.array([0.0])
    lo, hi = np.percentile(all_plotted_x, [2, 98])
    if hi <= lo:
        lo, hi = all_plotted_x.min(), all_plotted_x.max()
    if hi <= lo:
        lo, hi = -1e-6, 1e-6
    pad = (hi - lo) * 0.2
    ax.set_xlim(lo - pad, hi + pad)

    ax.axvline(0, color=style.PAPER_BORDER, linewidth=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([format_token_label(tokens[i], width=10) for i in order], fontfamily="monospace")
    ax.set_xlabel("Gradient × Input contribution")
    ax.set_title("Text token attribution", loc="left", fontsize=11, fontweight="bold")
    style.apply_chart_style(fig, ax)
    ax.grid(axis="x", color=style.PAPER_BORDER, linewidth=0.7, alpha=0.7)
    ax.grid(axis="y", visible=False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("Embedding activation", color=style.PAPER_TEXT_MUTED, fontsize=8.5)
    cbar.set_ticks([norm.vmin, norm.vmax])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(colors=style.PAPER_TEXT_MUTED, labelsize=8)

    fig.tight_layout()
    return fig


def show_xai_panel(model, tokenizer, cleaned_text, ids, mask, pix, pil_image, pred_class, container):
    """Render Grad-CAM + token attribution and return the explanation dict."""
    result = compute_explanations(model, tokenizer, ids, mask, pix, device, target_class=pred_class)
    grid = result["grid"]
    tokens = result["tokens"]
    importance = result["importance"]
    contrib_per_dim = result["contrib_per_dim"]
    activation_per_dim = result["activation_per_dim"]

    overlay = overlay_saliency(pil_image, grid)
    container.markdown(
        '<div class="cc-eyebrow" style="margin-top:0.5rem;">WHY THIS PREDICTION</div>',
        unsafe_allow_html=True,
    )

    show_image(container, overlay, "Grad-CAM — image regions driving the prediction")

    # Show at most the 15 most important tokens, in sentence order.
    MAX_BAR_TOKENS = 15
    if len(tokens) > MAX_BAR_TOKENS:
        keep_idx = np.sort(np.argsort(-importance)[:MAX_BAR_TOKENS])
    else:
        keep_idx = np.arange(len(tokens))
    display_tokens = [tokens[i] for i in keep_idx]
    display_importance = importance[keep_idx]

    fig, ax = plt.subplots(figsize=(max(6, len(display_tokens) * 0.6), 3.8))
    bar_colors = [style.BEACON_CMAP(0.15 + 0.75 * v) for v in display_importance]
    ax.bar(range(len(display_tokens)), display_importance, color=bar_colors)
    ax.set_xticks(range(len(display_tokens)))
    ax.set_xticklabels([])

    # Labels in two staggered rows to avoid overlap.
    for i, tok in enumerate(display_tokens):
        label = format_token_label(tok, width=10).replace("\n", "")
        y_offset = -0.05 if i % 2 == 0 else -0.16
        ax.text(
            i, y_offset, label,
            transform=ax.get_xaxis_transform(),
            ha="center", va="top",
            fontsize=8, fontfamily="monospace",
            color=style.PAPER_TEXT_MUTED,
        )

    ax.set_ylabel("Gradient sensitivity")
    title = "Text word sensitivity"
    if len(tokens) > MAX_BAR_TOKENS:
        title += f" (top {MAX_BAR_TOKENS} of {len(tokens)} shown)"
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    style.apply_chart_style(fig, ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.32)  # must come after tight_layout
    show_figure(container, fig)
    plt.close(fig)

    beeswarm_fig = plot_token_beeswarm(tokens, contrib_per_dim, activation_per_dim)
    show_figure(container, beeswarm_fig)
    plt.close(beeswarm_fig)

    support_words, support_scores, _ = compute_word_occlusion_support(
        model=model,
        tokenizer=tokenizer,
        text=cleaned_text,
        ids=ids,
        mask=mask,
        pix=pix,
        target_class=pred_class,
    )
    if len(support_words) > 0 and np.any(support_scores > 0):
        top_k = min(3, int(np.count_nonzero(support_scores > 0)))
        top_idx = np.argsort(-support_scores)[:top_k]
        top_words = [support_words[i] for i in top_idx if support_scores[i] > 0]
        if top_words:
            container.markdown(
                f'<span class="cc-latency">Words supporting this prediction: '
                f'<b style="color:{style.INK_TEXT} !important;">{", ".join(top_words)}</b></span>',
                unsafe_allow_html=True,
            )
    else:
        container.caption(
            "No single word produced a clear positive occlusion effect; the "
            "prediction may depend on word combinations or mainly on the image."
        )

    return result


def show_divergence_check(stage_results, container):
    """Cosine similarity of token importance between stages."""
    names = list(stage_results.keys())
    if len(names) < 2:
        return

    def cosine_sim(a, b):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

    container.markdown(
        '<div class="cc-eyebrow" style="margin-top:0.5rem;">CROSS-MODEL DIVERGENCE CHECK</div>',
        unsafe_allow_html=True,
    )

    rows_html = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name_a, name_b = names[i], names[j]
            imp_a = stage_results[name_a]["importance"]
            imp_b = stage_results[name_b]["importance"]
            if len(imp_a) != len(imp_b):
                rows_html.append(
                    f'<div class="cc-latency">{name_a} vs {name_b}: token counts differ '
                    f'({len(imp_a)} vs {len(imp_b)}), skipping comparison.</div>'
                )
                continue
            sim = cosine_sim(imp_a, imp_b)
            flag = " — nearly identical, worth checking these load different checkpoints" if sim > 0.98 else ""
            rows_html.append(
                f'<div class="cc-latency">{name_a} vs {name_b}: cosine similarity = {sim:.3f}{flag}</div>'
            )

    container.markdown("".join(rows_html), unsafe_allow_html=True)
    container.caption(
        "Similarity close to 1.0 means two stages are weighting the same words almost identically. "
        "Lower values confirm each model is genuinely attending to different parts of the text."
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if run_button:
    if uploaded_image is None or not text_input.strip():
        st.warning("Please provide both an image and some text.")
        st.stop()

    t0 = time.time()
    pil_image = Image.open(uploaded_image).convert("RGB")
    processor = get_processor()

    cleaned_text = clean_social_text(text_input)

    st.caption(f"Text used by model: {cleaned_text}")

    encoding = processor(
        text=[cleaned_text],
        images=pil_image,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_TEXT_LEN,
    )
    ids = encoding["input_ids"].squeeze(0)
    mask = encoding["attention_mask"].squeeze(0)
    pix = encoding["pixel_values"].squeeze(0)

    show_image(st, pil_image, "Input image", width=320)

    stage_results = {}

    # --- Stage 1: Informativeness ---
    resolved_info_ckpt = resolve_checkpoint_or_stop(
        stage_name="Informativeness",
        local_path=info_ckpt,
        repo_id=hf_repo_id,
        hub_filename=HF_CHECKPOINT_FILES["informativeness"],
        revision=hf_revision,
        source_mode=checkpoint_source_mode,
        token=hf_token,
    )
    try:
        info_model = get_informativeness_model(resolved_info_ckpt, device)
    except Exception as e:
        st.error(f"Could not load informativeness checkpoint at `{resolved_info_ckpt}`: {e}")
        st.stop()

    info_pred, info_probs = predict(info_model, ids, mask, pix)
    is_informative = info_pred == 1
    strip_color = style.result_color(0.0 if is_informative else 1.0)

    st.markdown(style.card_open("STAGE 1 / 3", "Informativeness", strip_color), unsafe_allow_html=True)
    show_probs(INFORMATIVE_LABELS, info_probs)
    if show_xai:
        stage_results["Informativeness"] = show_xai_panel(info_model, processor.tokenizer, cleaned_text, ids, mask, pix, pil_image, info_pred, st)
    st.markdown(style.card_close(), unsafe_allow_html=True)

    info_model = release_model(info_model)

    if not is_informative and not force_continue:
        st.info(
            "Predicted **Not Informative** — humanitarian category and damage "
            "severity are skipped (this mirrors the CrisisMMD task design). "
            "Tick the sidebar override to run them anyway."
        )
        st.markdown(f'<span class="cc-latency">Total latency: {(time.time() - t0)*1000:.0f} ms</span>', unsafe_allow_html=True)
        st.stop()

    # --- Stage 2: Humanitarian category ---
    resolved_human_ckpt = resolve_checkpoint_or_stop(
        stage_name="Humanitarian-category",
        local_path=human_ckpt,
        repo_id=hf_repo_id,
        hub_filename=HF_CHECKPOINT_FILES["humanitarian"],
        revision=hf_revision,
        source_mode=checkpoint_source_mode,
        token=hf_token,
    )
    try:
        human_model = get_humanitarian_model(resolved_human_ckpt, device)
    except Exception as e:
        st.error(f"Could not load humanitarian checkpoint at `{resolved_human_ckpt}`: {e}")
        st.stop()

    human_pred, human_probs = predict(human_model, ids, mask, pix)
    not_humanitarian_idx = 2
    human_severity = 0.15 if human_pred == not_humanitarian_idx else 0.55
    st.markdown(style.card_open("STAGE 2 / 3", "Humanitarian Category", style.result_color(human_severity)), unsafe_allow_html=True)
    show_probs(HUMANITARIAN_LABELS, human_probs)
    if show_xai:
        stage_results["Humanitarian"] = show_xai_panel(human_model, processor.tokenizer, cleaned_text, ids, mask, pix, pil_image, human_pred, st)
    st.markdown(style.card_close(), unsafe_allow_html=True)

    human_model = release_model(human_model)

    # --- Stage 3: Damage severity ---
    resolved_damage_ckpt = resolve_checkpoint_or_stop(
        stage_name="Damage-severity",
        local_path=damage_ckpt,
        repo_id=hf_repo_id,
        hub_filename=HF_CHECKPOINT_FILES["damage"],
        revision=hf_revision,
        source_mode=checkpoint_source_mode,
        token=hf_token,
    )
    try:
        damage_model = get_damage_model(resolved_damage_ckpt, device)
    except Exception as e:
        st.error(f"Could not load damage-severity checkpoint at `{resolved_damage_ckpt}`: {e}")
        st.stop()

    damage_pred, damage_probs = predict(damage_model, ids, mask, pix)
    damage_severity_map = {0: 1.0, 1: 0.5, 2: 0.05}  # Severe / Mild / None
    st.markdown(style.card_open("STAGE 3 / 3", "Damage Severity", style.result_color(damage_severity_map.get(damage_pred, 0.5))), unsafe_allow_html=True)
    show_probs(DAMAGE_LABELS, damage_probs)
    if show_xai:
        stage_results["Damage Severity"] = show_xai_panel(damage_model, processor.tokenizer, cleaned_text, ids, mask, pix, pil_image, damage_pred, st)
    st.markdown(style.card_close(), unsafe_allow_html=True)

    damage_model = release_model(damage_model)

    if show_xai and len(stage_results) >= 2:
        st.markdown(style.card_open("DIAGNOSTIC", "Model Attribution Comparison", style.CURRENT), unsafe_allow_html=True)
        show_divergence_check(stage_results, st)
        st.markdown(style.card_close(), unsafe_allow_html=True)

    st.markdown(
        f'<span class="cc-latency">✓ Done — total latency: {(time.time() - t0)*1000:.0f} ms</span>',
        unsafe_allow_html=True,
    )