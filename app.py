import streamlit as st
from streamlit.components.v1 import html as embed_html
import math
from base64 import b64encode
from datetime import datetime
from html import escape
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from inspection_report import build_inspection_pdf, OBSERVATION_LIMIT, MEASUREMENT_LIMIT
from crack_ml import predict_image

# Try to import PIL
try:
    from PIL import Image, ImageOps, ImageFilter, ImageEnhance
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# iPhone and some Android camera applications return HEIC/HEIF photos.  Pillow
# needs this optional plugin before it can open and convert those captures.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_PIXELS = 24_000_000
PATTERNS = {
    "horizontal": "Mostly horizontal lines",
    "vertical": "Mostly vertical lines",
    "diagonal": "Diagonal lines",
    "stair_step": "Step-like lines",
    "map_crazing": "Scattered or web-like lines",
    "inconclusive": "No clear pattern identified",
}
MODEL_VISUAL_CLASSES = {
    "diagonal": "diagonal", "hairline_shrinkage": "inconclusive", "horizontal": "horizontal",
    "map_crazing": "map_crazing", "stair_step": "stair_step", "vertical_settlement_minor": "vertical",
}


def decode_photo(contents: bytes) -> "Image.Image":
    """Decode a bounded upload entirely in memory and discard source metadata."""
    if not contents or len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose a photo smaller than 15 MiB.")
    with Image.open(BytesIO(contents)) as original:
        if original.format not in {"JPEG", "PNG", "WEBP", "HEIF", "HEIC"} or getattr(original, "is_animated", False):
            raise ValueError("Choose a single JPG, PNG, WebP, or HEIC photo.")
        if (min(original.size) < 24 or max(original.size) > 12_000 or
                original.width * original.height > MAX_UPLOAD_PIXELS):
            raise ValueError("Choose a photo between 24 pixels and 12,000 pixels per side, up to 24 megapixels.")
        photo = ImageOps.exif_transpose(original).convert("RGB")
    photo.info.clear()
    return photo


class ImageAnalyzer:
    def __init__(self):
        self.edge_threshold = 30

    def analyze_image(self, photo):
        self.preview_hotspot = None
        if not PIL_AVAILABLE:
            return {"error": "Pillow not installed", "success": False}
        try:
            img = photo.convert("RGB")
        except (OSError, ValueError):
            return {"error": "The photo could not be read.", "success": False}

        img = self._resize_for_analysis(img)
        width, height = img.size

        if NUMPY_AVAILABLE:
            img_array = np.array(img)
            gray = self._to_grayscale_numpy(img_array)
            edges = self._detect_edges_numpy(gray)
            lines = self._detect_lines_numpy(edges)
            crack_mask = self._segment_cracks_numpy(gray, edges)
            features = self._extract_features_numpy(crack_mask, lines, width, height)
        else:
            gray = self._to_grayscale_pil(img)
            edges = self._detect_edges_pil(gray)
            lines = self._detect_lines_pil(edges, width, height)
            crack_mask = self._segment_cracks_pil(gray, edges)
            features = self._extract_features_pil(crack_mask, lines, width, height)

        classification = self._classify_crack(features, width, height)
        return {"success": True, "image_size": (width, height), "features": features,
                "classification": classification, "visualization_available": True}

    def _resize_for_analysis(self, img, max_dim=800):
        w, h = img.size
        if max(w, h) > max_dim:
            ratio = max_dim / max(w, h)
            return img.resize((max(1, int(w*ratio)), max(1, int(h*ratio))), Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.BICUBIC)
        return img

    def _to_grayscale_numpy(self, img_array):
        return np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)

    def _to_grayscale_pil(self, img):
        return img.convert("L")

    def _detect_edges_numpy(self, gray):
        sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
        sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
        padded = np.pad(gray, 1, mode='edge')
        gx = np.zeros_like(gray, dtype=np.float32)
        gy = np.zeros_like(gray, dtype=np.float32)
        for i in range(3):
            for j in range(3):
                gx += sobel_x[i,j] * padded[i:i+gray.shape[0], j:j+gray.shape[1]]
                gy += sobel_y[i,j] * padded[i:i+gray.shape[0], j:j+gray.shape[1]]
        magnitude = np.sqrt(gx**2 + gy**2)
        magnitude = (magnitude / max(magnitude.max(),1) * 255).astype(np.uint8)
        return (magnitude > self.edge_threshold).astype(np.uint8) * 255

    def _detect_edges_pil(self, gray):
        edges = gray.filter(ImageFilter.FIND_EDGES)
        enhancer = ImageEnhance.Contrast(edges)
        return enhancer.enhance(2.0)

    def _detect_lines_numpy(self, edges):
        edge_pixels = np.argwhere(edges > 128)
        if len(edge_pixels) < 50:
            return []
        if len(edge_pixels) > 2000:
            edge_pixels = edge_pixels[np.linspace(0, len(edge_pixels)-1, 2000, dtype=int)]
        orientations = []
        h, w = edges.shape
        for y, x in edge_pixels[::10]:
            y1, y2 = max(0,y-5), min(h,y+6)
            x1, x2 = max(0,x-5), min(w,x+6)
            neighborhood = edges[y1:y2, x1:x2]
            coords = np.argwhere(neighborhood > 128)
            if len(coords) < 3:
                continue
            coords = coords - coords.mean(axis=0)
            if coords.shape[0] > 1:
                cov = np.cov(coords.T)
                if cov.shape == (2,2):
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    if eigvals[1] > 0:
                        angle = math.degrees(math.atan2(eigvecs[1,1], eigvecs[0,1]))
                        orientations.append(angle)
        if not orientations:
            return []
        bins = {"vertical":0, "horizontal":0, "diagonal":0, "other":0}
        for angle in orientations:
            norm = angle % 180
            if norm < 20 or norm > 160:
                bins["vertical"] += 1
            elif 70 <= norm <= 110:
                bins["horizontal"] += 1
            elif (20 <= norm < 70) or (110 < norm <= 160):
                bins["diagonal"] += 1
            else:
                bins["other"] += 1
        total = sum(bins.values())
        if total == 0:
            return []
        return [{"orientation":k, "count":v, "percentage":v/total*100} for k,v in sorted(bins.items(), key=lambda x:-x[1])]

    def _detect_lines_pil(self, edges, width, height):
        return []  # Without NumPy we do not guess an orientation.

    def _segment_cracks_numpy(self, gray, edges):
        return ((gray < 80) & (edges > 128)).astype(np.uint8) * 255

    def _segment_cracks_pil(self, gray, edges):
        gd = list(gray.getdata())
        ed = list(edges.getdata())
        mask = Image.new("L", gray.size)
        mask.putdata([255 if g<80 and e>100 else 0 for g,e in zip(gd,ed)])
        return mask

    def _extract_features_numpy(self, crack_mask, lines, width, height):
        crack_pixels = np.sum(crack_mask > 0)
        total = width * height
        labeled = self._simple_label_numpy(crack_mask)
        num_components = labeled.max()
        bbox_width = bbox_height = aspect_ratio = est_width = largest_pixels = 0
        if num_components > 0:
            counts = np.bincount(labeled.flat)[1:]
            if len(counts) > 0:
                largest = np.argmax(counts) + 1
                largest_pixels = int(counts[largest - 1])
                coords = np.argwhere(labeled == largest)
                if len(coords) > 0:
                    y_min, x_min = coords.min(axis=0)
                    y_max, x_max = coords.max(axis=0)
                    if largest_pixels > 1:
                        midpoint = ((y_min + y_max) / 2, (x_min + x_max) / 2)
                        y, x = coords[np.argmin(np.sum((coords - midpoint) ** 2, axis=1))]
                        self.preview_hotspot = ((float(x) + .5) / width, (float(y) + .5) / height)
                    bbox_width = x_max - x_min
                    bbox_height = y_max - y_min
                    aspect_ratio = bbox_height / max(bbox_width, 1)
                    crack_length = max(bbox_width, bbox_height)
                    # Use only the largest component.  Dividing every dark edge
                    # in the image by one crack's length greatly exaggerates the
                    # apparent thickness of a crack.
                    est_width = largest_pixels / max(crack_length, 1)
        dom = lines[0]["orientation"] if lines else "unknown"
        conf = lines[0]["percentage"] if lines else 0
        return {
            "crack_ratio": round(crack_pixels/total*100, 2),
            "num_components": int(num_components),
            "bbox_width": int(bbox_width), "bbox_height": int(bbox_height),
            "aspect_ratio": round(aspect_ratio, 2),
            "estimated_width_pixels": round(est_width, 2),
            "largest_component_pixels": largest_pixels,
            "largest_component_ratio": round(largest_pixels / total * 100, 4),
            "dominant_orientation": dom,
            "orientation_confidence": round(conf, 1),
            "stair_step_score": round(self._detect_stair_step_numpy(crack_mask, width, height), 2),
            "crazing_score": round(self._detect_crazing_numpy(num_components), 2),
            "total_crack_pixels": int(crack_pixels)
        }

    def _extract_features_pil(self, crack_mask, lines, width, height):
        visible = sum(p > 128 for p in crack_mask.getdata())
        return {"crack_ratio": round(visible/(width*height)*100, 2), "total_crack_pixels": visible}

    def _simple_label_numpy(self, mask):
        h, w = mask.shape
        labeled = np.zeros((h,w), dtype=np.int32)
        label = 1
        for y in range(h):
            for x in range(w):
                if mask[y,x] > 0 and labeled[y,x] == 0:
                    stack = [(y,x)]
                    while stack:
                        cy, cx = stack.pop()
                        if 0<=cy<h and 0<=cx<w and mask[cy,cx]>0 and labeled[cy,cx]==0:
                            labeled[cy,cx] = label
                            stack.extend([(cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)])
                    label += 1
        return labeled

    def _detect_stair_step_numpy(self, mask, width, height):
        h, w = mask.shape
        h_score = v_score = 0
        for y in range(0, h, max(h//20,1)):
            runs = self._find_runs(mask[y,:])
            h_score += sum(1 for s,e in runs if e-s > w*0.1)
        for x in range(0, w, max(w//20,1)):
            runs = self._find_runs(mask[:,x])
            v_score += sum(1 for s,e in runs if e-s > h*0.1)
        return min((h_score+v_score)/10, 1.0) if h_score>2 and v_score>2 else 0.0

    def _detect_crazing_numpy(self, number_of_components):
        return min(number_of_components/50, 1.0) if number_of_components > 10 else 0.0

    def _find_runs(self, arr):
        runs, in_run, start = [], False, 0
        for i, v in enumerate(arr):
            if v > 0 and not in_run:
                in_run, start = True, i
            elif v == 0 and in_run:
                in_run = False
                runs.append((start, i))
        if in_run:
            runs.append((start, len(arr)))
        return runs

    def _classify_crack(self, features, img_width, img_height):
        orientation = features.get("dominant_orientation", "unknown")
        strongest = features.get("largest_component_pixels", 0)
        aspect = features.get("aspect_ratio", 0)
        evidence = features.get("orientation_confidence", 0)
        pattern = "inconclusive"
        if strongest >= max(12, min(img_width, img_height) * .04):
            if features.get("stair_step_score", 0) > .45:
                pattern = "stair_step"
            elif orientation == "horizontal" and aspect < .45 and evidence >= 55:
                pattern = "horizontal"
            elif orientation == "vertical" and aspect > 1.8 and evidence >= 55:
                pattern = "vertical"
            elif orientation == "diagonal" and .45 < aspect < 2.3 and evidence >= 55:
                pattern = "diagonal"
            elif features.get("crazing_score", 0) > .35 and evidence < 55:
                pattern = "map_crazing"
        return {"primary_type": pattern}


def analyze_photo(photo: "Image.Image") -> dict:
    analyzer = ImageAnalyzer()
    result = analyzer.analyze_image(photo)
    if not result.get("success"):
        return result

    pattern = result["classification"]["primary_type"]
    model = predict_image(photo)
    if model and model["primary_confidence"] >= .60:
        candidate = MODEL_VISUAL_CLASSES.get(model["primary_type"], "inconclusive")
        if candidate == pattern and candidate != "inconclusive":
            result["method"] = "Image geometry and optional local model agreed"
        elif candidate != "inconclusive" and pattern != "inconclusive":
            pattern = "inconclusive"
            result["method"] = "Image geometry and optional local model disagreed"
    result.setdefault("method", "Image geometry")
    result["classification"]["primary_type"] = pattern
    result["observation"] = PATTERNS[pattern]
    result["preview_hotspot"] = analyzer.preview_hotspot if pattern != "inconclusive" else None
    result["generated_at"] = datetime.now()
    # Physical dimensions are intentionally not inferred from pixels in this UI.
    return result


@st.dialog("Photo observation report", width="large")
def render_report(result: dict, wall_material: str, report_pdf: bytes) -> None:
    with st.container(border=True, key="report-summary"):
        st.caption(f"{wall_material} (your selection) · {result['generated_at']:%d %b %Y, %H:%M}")
        st.subheader(result["observation"])
        st.info(OBSERVATION_LIMIT)
    findings, photo_limits, export = st.tabs(["Observations", "Image limits", "Export report"])
    with findings:
        st.write("The result describes visible line-like features, not a confirmed crack type.")
        st.caption(result["method"])
        st.write("Record the location and date. Share the photo and context with a qualified structural engineer if you need an assessment.")
    with photo_limits:
        st.write(MEASUREMENT_LIMIT)
        st.write("Lighting, wall texture, stains, joints, and camera perspective can change the result. The 3D preview is illustrative; it does not measure depth.")
    with export:
        st.caption("The PDF includes your submitted photo and the limits of this observation.")
        render_pdf_download(report_pdf, "dialog")


def render_pdf_download(report_pdf: bytes | None, location: str) -> None:
    st.download_button(
        "Download PDF report", report_pdf or b"", file_name="wall-photo-observations.pdf",
        mime="application/pdf", key=f"pdf_{location}", disabled=report_pdf is None,
        on_click="ignore", type="primary", width="stretch",
    )



def render_wall_viewer(photo: "Image.Image", filename: str, result: dict | None = None) -> None:
    preview = photo.convert("RGB")
    preview.thumbnail((1600, 1600))
    texture = BytesIO()
    preview.save(texture, format="JPEG", quality=86)
    relief = BytesIO()
    shading = preview.convert("L")
    shading.thumbnail((820, 820))
    shading.filter(ImageFilter.EMBOSS).save(relief, format="JPEG", quality=80)
    viewer = Path(__file__).with_name("wall_viewer.html").read_text(encoding="utf-8")
    viewer = viewer.replace("__TEXTURE__", b64encode(texture.getvalue()).decode("ascii"))
    viewer = viewer.replace("__RELIEF__", b64encode(relief.getvalue()).decode("ascii"))
    viewer = viewer.replace("__ASPECT__", str(preview.width / preview.height))
    viewer = viewer.replace("__TINT__", "neutral")
    hotspot = result.get("preview_hotspot") if result else None
    pin = details = ""
    if hotspot:
        x, y = hotspot
        pin = (
            f'<button class="hotspot" type="button" style="left:{x:.1%};top:{y:.1%}" '
            'aria-label="Show highlighted image region" aria-controls="hotspot-note" '
            'aria-expanded="false">+</button>'
        )
        details = '<p class="note" id="hotspot-note" hidden>Highlighted image feature. It may be a crack, joint, shadow, or texture.</p>'
    viewer = viewer.replace("__HOTSPOT__", pin).replace("__HOTSPOT_NOTE__", details)
    viewer = viewer.replace("__FILENAME__", escape(filename, quote=True))
    with st.container(key="photo-frame"):
        embed_html(viewer, height=440, tab_index=0)


def render_analysis_status(slot, result: dict, wall_material: str, report_pdf: bytes | None = None) -> None:
    with slot.container():
        if not result.get("success"):
            st.error(f"Analysis could not finish. {result.get('error', 'Try a clearer photo.')}")
            return
        st.html(f"""
            <div class="analysis-result" data-risk="neutral">
              <div role="status">
                <div class="analysis-state">Photo observation complete</div>
                <span class="result-label">Visible pattern</span>
                <strong>{escape(result["observation"])}</strong>
                <p>{escape(OBSERVATION_LIMIT)}</p>
              </div>
            </div>
        """)
        if report_pdf and st.button("View observation report", key="open_inspection_report", type="primary", width="stretch"):
            render_report(result, wall_material, report_pdf)


def render_workspace() -> None:
    intake, preview, result_panel = st.columns([1, 1.18, 1])
    with intake:
        with st.container(border=True, key="inspection-setup"):
            st.subheader("1. Add a photo", anchor=False)
            st.caption("Processed in this session. This app does not save uploads to disk or collect them for training.")
            image_file = st.file_uploader(
                "Wall photo",
                type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                key="crack_image_input",
                label_visibility="collapsed",
            )
            camera_photo = None
            if st.toggle("Use camera", key="enable_wall_camera"):
                camera_photo = st.camera_input("Take a wall photo", key="wall_camera")
            materials = {
                "Unknown": "Unknown",
                "Concrete (poured foundation)": "Concrete",
                "Brick / Block (masonry)": "Brick / block",
                "Plaster / Drywall (interior)": "Plaster / drywall",
            }
            wall_material = st.pills(
                "Wall material",
                list(materials),
                default="Unknown",
                format_func=materials.get,
                help="Recorded as your selection in the observation report.",
            ) or "Unknown"

            image_file = camera_photo if camera_photo is not None else image_file
            photo = None
            if image_file is not None:
                try:
                    if image_file.size > MAX_UPLOAD_BYTES:
                        raise ValueError("Choose a photo smaller than 15 MiB.")
                    photo = decode_photo(image_file.getvalue())
                except ValueError as error:
                    st.error(str(error))
                except (OSError, Image.DecompressionBombError):
                    st.error("We could not open this photo. Try a different JPG or PNG file.")
    with result_panel:
        with st.container(border=True, key="inspection-result"):
            st.subheader("3. Review findings", anchor=False)
            status = st.empty()
            analyze = st.button(
                "Analyze crack", type="primary", width="stretch", disabled=photo is None
            )

    inspection_key = None
    if photo is not None:
        inspection_key = (sha256(image_file.getvalue()).hexdigest(), wall_material)
    saved = st.session_state.get("inspection_result")
    if saved and saved[0] != inspection_key:
        del st.session_state["inspection_result"]
        saved = None

    if analyze and photo is not None:
        status.markdown(
            '<div class="analysis-running scan-active" role="status">'
            '<span class="activity-dot" aria-hidden="true"></span>'
            'Analyzing the crack pattern…</div>',
            unsafe_allow_html=True,
        )
    elif saved:
        render_analysis_status(status, saved[1], wall_material)
    elif photo is not None:
        status.caption("Photo ready. Select Analyze crack to run the screening.")
    else:
        status.caption("Add a photo to review visible patterns and their limitations.")

    with preview:
        render_photo_panel(photo, filename=image_file.name if photo is not None else "")

    if analyze and photo is not None:
        try:
            result = analyze_photo(photo)
        except (OSError, ValueError):
            result = {"success": False, "error": "Try a different JPG or PNG file."}
        if result.get("success"):
            display_photo = photo.convert("RGB")
            display_photo.thumbnail((1600, 1600))
            st.session_state["completed_inspection"] = (
                display_photo, photo.size, image_file.name, wall_material, result
            )
            st.session_state.pop("inspection_result", None)
            for key in ("crack_image_input", "wall_camera", "enable_wall_camera"):
                st.session_state.pop(key, None)
        else:
            st.session_state["inspection_result"] = (inspection_key, result)
        st.rerun()


def render_photo_panel(photo, filename="", result=None, original_size=None) -> None:
    with st.container(border=True, key="inspection-preview"):
        st.subheader("2. Inspect the photo", anchor=False)
        if photo is None:
            st.html(
                """
                <div class="photo-empty">
                  <div class="empty-model" aria-hidden="true"></div>
                  <strong>Your photo appears here</strong>
                  <span>Upload a photo to examine the crack in 3D or view the original in 2D.</span>
                </div>
                """
            )
            return
        width, height = original_size or photo.size
        st.caption(f"{filename} · {width:,} × {height:,} px")
        render_wall_viewer(photo, filename, result)


def reset_completed_inspection() -> None:
    st.session_state.pop("completed_inspection", None)
    st.session_state.pop("inspection_pdf", None)
    st.session_state.pop("inspection_result", None)


def render_completed_inspection(completed, report_pdf: bytes) -> None:
    photo, original_size, filename, wall_material, result = completed
    intake, viewer, summary = st.columns([1, 1.18, 1])
    with intake:
        with st.container(border=True, key="inspection-setup"):
            st.subheader("1. Add a photo", anchor=False)
            st.caption(f"Wall material: {wall_material}")
            st.button("Start over", width="stretch", on_click=reset_completed_inspection)
    with viewer:
        render_photo_panel(photo, filename, result, original_size)
    with summary:
        with st.container(border=True, key="inspection-result"):
            st.subheader("3. Review findings", anchor=False)
            render_analysis_status(st.empty(), result, wall_material, report_pdf)


def render_reference() -> None:
    st.write("Pattern names describe appearance only. A wall can have more than one pattern, and similar lines can have different causes.")
    for name in PATTERNS.values():
        st.write("• " + name)


def render_classic_header() -> None:
    st.html(
        """
        <header class="site-nav">
          <a class="wordmark" href="#top"><span class="wordmark-icon" aria-hidden="true"></span>Wall Crack Analyzer</a>
          <nav aria-label="Site navigation">
            <a href="#how-it-works">How it works</a>
            <a href="#analyzer">Inspection</a>
            <a href="#report">Report</a>
            <a href="#crack-guide">Crack guide</a>
            <a class="button-link primary-link" href="#analyzer">Analyze a photo</a>
          </nav>
        </header>
        <section class="inspection-header" id="top">
          <div>
            <p class="inspection-brand">Photo-based crack screening</p>
            <h1>Document what you can see in a wall photo.</h1>
            <p class="hero-description">Upload a wall photo, examine it in 3D, and record visible patterns with their limitations.</p>
            <div class="hero-actions">
              <a class="button-link primary-link" href="#analyzer">Upload a photo</a>
              <a class="button-link" href="#crack-guide">Browse crack patterns</a>
            </div>
          </div>
          <figure class="hero-figure">
            <div class="illustration">
              <span class="sample-label sample-type">Illustrative hairline crack</span>
              <div class="hero-slab" aria-hidden="true"><span class="hero-scan"></span></div>
              <span class="sample-label sample-confidence">Surface detail</span>
            </div>
            <figcaption>Example surface. The 3D view illustrates appearance, not depth.</figcaption>
          </figure>
        </section>
        """
    )


def render_overview(report_pdf: bytes | None) -> None:
    st.html(
        """
        <section class="page-section tinted-section" id="how-it-works">
          <h2>How photo screening works</h2>
          <div class="feature-grid">
            <article><span>01</span><h3>Add a photo</h3><p>Upload or use the camera, then choose the wall material.</p></article>
            <article><span>02</span><h3>Inspect</h3><p>Zoom, pan, and rotate the slab, or switch to the 2D photo.</p></article>
            <article><span>03</span><h3>Analyze</h3><p>See visible line patterns, or an inconclusive result.</p></article>
            <article><span>04</span><h3>Review and export</h3><p>Save an observation PDF with your photo and its limitations.</p></article>
          </div>
        </section>
        """
    )
    with st.container(key="report-overview"):
        heading, downloads = st.columns([1, 1])
        with heading:
            st.html('<h2 class="section-heading" id="report">Your report</h2>')
        with downloads:
            render_pdf_download(report_pdf, "overview")
        st.html("""
          <div class="feature-grid report-grid">
            <article><h3>Visible pattern</h3><p>Line direction or an inconclusive result.</p></article>
            <article><h3>Photo limitations</h3><p>Why a photo cannot establish physical dimensions or safety.</p></article>
            <article><h3>Documentation</h3><p>Keep a dated record and note the location.</p></article>
            <article><h3>Professional review</h3><p>Share the report if you need an on-site assessment.</p></article>
          </div>
        """)


def render_guide_cards() -> None:
    patterns = (
        ("Hairline", "A fine line visible in the image.", "hairline"),
        ("Stair-step", "A series of alternating short turns.", "stair"),
        ("Horizontal", "A line that appears roughly level.", "horizontal"),
        ("Vertical", "A line that appears roughly upright.", "vertical"),
    )
    cards = "".join(
        f'<article><div class="pattern-sample {style}" aria-hidden="true"></div>'
        f'<h3>{title}</h3><p>{description}</p></article>'
        for title, description, style in patterns
    )
    st.html(f'<h2 class="section-heading" id="crack-guide">Guide to crack patterns</h2><div class="feature-grid guide-grid">{cards}</div>')


def main() -> None:
    st.set_page_config(page_title="Wall Crack Analyzer", layout="wide")
    st.html(Path(__file__).with_name("inspection.css"))
    if "design" in st.query_params:
        del st.query_params["design"]

    completed = st.session_state.get("completed_inspection")
    report_pdf = None
    if completed:
        report_pdf = st.session_state.get("inspection_pdf")
        if report_pdf is None:
            photo, _, _, wall_material, result = completed
            report_pdf = build_inspection_pdf(photo, wall_material, result)
            st.session_state["inspection_pdf"] = report_pdf

    render_classic_header()

    with st.container(key="analyzer-section"):
        st.html('<h2 class="section-heading" id="analyzer">Inspect a wall crack</h2>')
        if completed:
            render_completed_inspection(completed, report_pdf)
        else:
            render_workspace()

    render_overview(report_pdf)

    with st.container(key="guide-section"):
        render_guide_cards()
        with st.expander("View the full crack reference"):
            render_reference()

    st.html('<footer class="site-footer">Photo observations only. Structural safety can only be assessed on site by a qualified professional.</footer>')


if __name__ == "__main__":
    main()
