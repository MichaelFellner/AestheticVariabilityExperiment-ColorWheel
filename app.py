#straight AI code
import base64
import html
import io
import random
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Color Splotch Explorer",
    layout="wide",
)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MAX_PROCESS_DIM = 1400

USER_AGENT = (
    "ColorSplotchExplorer/1.0 "
    "(local Streamlit image-processing application)"
)


# ============================================================
# IMAGE LOADING
# ============================================================

def decode_image(data: bytes) -> Image.Image:
    """
    Decode image bytes and return an RGB Pillow image.
    Also respects EXIF orientation.
    """
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def image_to_jpeg_bytes(
    img: Image.Image,
    quality: int = 90,
) -> bytes:
    buf = io.BytesIO()

    img.convert("RGB").save(
        buf,
        format="JPEG",
        quality=quality,
        optimize=True,
    )

    return buf.getvalue()


def load_url(url: str) -> bytes:
    """
    Download an image and make sure Pillow can decode it.
    """
    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": USER_AGENT},
        allow_redirects=True,
    )

    response.raise_for_status()

    data = response.content

    # Validate image.
    decode_image(data)

    return data


def search_commons(query: str) -> tuple[bytes, str]:
    """
    Search Wikimedia Commons for images.

    One raster image is randomly selected from the first
    batch of search results.
    """

    params = {
        "action": "query",
        "format": "json",

        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,   # File namespace
        "gsrlimit": 20,

        "prop": "imageinfo",
        "iiprop": "url|mime",

        # Ask Commons for a reasonably sized thumbnail.
        "iiurlwidth": 1400,
    }

    response = requests.get(
        COMMONS_API,
        params=params,
        timeout=20,
        headers={"User-Agent": USER_AGENT},
    )

    response.raise_for_status()

    data = response.json()

    pages = (
        data
        .get("query", {})
        .get("pages", {})
    )

    candidates = []

    for page in pages.values():

        infos = page.get("imageinfo", [])

        if not infos:
            continue

        info = infos[0]

        mime = info.get("mime", "")

        # Stick to formats Pillow can trivially handle.
        if mime not in {
            "image/jpeg",
            "image/png",
            "image/webp",
        }:
            continue

        url = (
            info.get("thumburl")
            or info.get("url")
        )

        if url:
            candidates.append(
                (
                    url,
                    page.get("title", query)
                )
            )

    if not candidates:
        raise RuntimeError(
            "No JPEG/PNG/WebP results found."
        )

    url, title = random.choice(candidates)

    return load_url(url), title


def random_picsum() -> tuple[bytes, str]:
    """
    Get a random 1200 x 800 photograph from Lorem Picsum.
    """

    seed = uuid.uuid4().hex

    url = (
        f"https://picsum.photos/"
        f"seed/{seed}/1200/800"
    )

    return (
        load_url(url),
        f"Lorem Picsum random image ({seed[:8]})"
    )


def resize_for_processing(
    img: Image.Image,
    max_dim: int = MAX_PROCESS_DIM,
) -> Image.Image:
    """
    Prevent giant uploaded photographs from making flood-fill
    processing unnecessarily slow.
    """

    width, height = img.size

    scale = min(
        1.0,
        max_dim / max(width, height)
    )

    if scale == 1.0:
        return img

    new_width = round(width * scale)
    new_height = round(height * scale)

    return img.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )


# ============================================================
# EDGE DETECTION
# ============================================================

def canny_edges(
    rgb: np.ndarray,
    sensitivity: float,
) -> np.ndarray:
    """
    sensitivity = 0...100

    Higher sensitivity:
        lower Canny thresholds
        more edges detected

    Lower sensitivity:
        higher thresholds
        only stronger edges detected
    """

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY,
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0,
    )

    # sensitivity 0   -> high threshold ~240
    # sensitivity 100 -> high threshold ~40

    high = int(
        round(
            240 - 2.0 * sensitivity
        )
    )

    high = int(
        np.clip(
            high,
            20,
            255,
        )
    )

    low = max(
        5,
        int(round(high * 0.42))
    )

    edges = cv2.Canny(
        gray,
        low,
        high,
        L2gradient=True,
    )

    # Make detected edges slightly thicker.
    # This makes them more reliable flood-fill boundaries.
    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    edges = cv2.dilate(
        edges,
        kernel,
        iterations=1,
    )

    return edges


# ============================================================
# SPLOTCH GENERATION
# ============================================================

def one_bucket_region(
    lab: np.ndarray,
    edges: np.ndarray,
    used: np.ndarray,
    seed_x: int,
    seed_y: int,
) -> np.ndarray:
    """
    Produce one paint-bucket-like splotch.

    Two things limit the flood fill:

    1. Detected edges act as walls.
    2. Pixels need to remain reasonably similar in Lab color
       to the seed pixel.

    #2 is useful because real-world Canny edges frequently
    contain small gaps. Without the color restriction, a gap
    could cause the bucket to flood most of the image.
    """

    height, width = edges.shape

    # OpenCV floodFill requires a border 2 pixels larger
    # than the source image.
    ff_mask = np.zeros(
        (height + 2, width + 2),
        dtype=np.uint8,
    )

    barrier = (
        (edges > 0)
        | used
    )

    # Any non-zero pixel in the flood-fill mask acts
    # as a barrier.
    ff_mask[1:-1, 1:-1][barrier] = 1

    # Color tolerance in Lab space.
    #
    # L = lightness
    # a/b = chromatic dimensions
    #
    # Allow somewhat more lightness variation than
    # chromatic variation.
    lower_difference = (16, 9, 9)
    upper_difference = (16, 9, 9)

    flags = (
        4
        | cv2.FLOODFILL_MASK_ONLY
        | cv2.FLOODFILL_FIXED_RANGE
        | (255 << 8)
    )

    work = lab.copy()

    cv2.floodFill(
        work,
        ff_mask,
        seedPoint=(seed_x, seed_y),
        newVal=(0, 0, 0),
        loDiff=lower_difference,
        upDiff=upper_difference,
        flags=flags,
    )

    region = (
        ff_mask[1:-1, 1:-1]
        == 255
    )

    return region


def choose_splotches(
    rgb: np.ndarray,
    edges: np.ndarray,
    ns: int,
) -> list[np.ndarray]:
    """
    Pick NS random non-overlapping splotches.
    """

    height, width = edges.shape
    total_pixels = height * width

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB,
    )

    used = np.zeros(
        (height, width),
        dtype=bool,
    )

    # Prevent microscopic specks.
    min_area = max(
        30,
        int(total_pixels * 0.00015),
    )

    # Initially reject enormous regions.
    max_area = int(
        total_pixels * 0.22
    )

    valid_seed_pixels = np.argwhere(
        edges == 0
    )

    if len(valid_seed_pixels) == 0:
        return []

    masks = []

    attempts = 0
    max_attempts = max(
        300,
        ns * 120,
    )

    # --------------------------------------------------------
    # First pass: stricter region-size criteria
    # --------------------------------------------------------

    while (
        len(masks) < ns
        and attempts < max_attempts
    ):

        attempts += 1

        y, x = valid_seed_pixels[
            random.randrange(
                len(valid_seed_pixels)
            )
        ]

        if used[y, x]:
            continue

        region = one_bucket_region(
            lab,
            edges,
            used,
            int(x),
            int(y),
        )

        area = int(
            region.sum()
        )

        if area < min_area:
            continue

        if area > max_area:
            continue

        masks.append(region)

        used |= region

    # --------------------------------------------------------
    # Second pass:
    # relax the size restriction if we could not find enough.
    # --------------------------------------------------------

    relaxed_attempts = 0

    while (
        len(masks) < ns
        and relaxed_attempts < max_attempts
    ):

        relaxed_attempts += 1

        y, x = valid_seed_pixels[
            random.randrange(
                len(valid_seed_pixels)
            )
        ]

        if used[y, x]:
            continue

        region = one_bucket_region(
            lab,
            edges,
            used,
            int(x),
            int(y),
        )

        area = int(
            region.sum()
        )

        relaxed_min = max(
            10,
            min_area // 3,
        )

        relaxed_max = int(
            total_pixels * 0.55
        )

        if area < relaxed_min:
            continue

        if area > relaxed_max:
            continue

        masks.append(region)

        used |= region

    return masks


# ============================================================
# COLOR TRANSFORMATION
# ============================================================

def transformation_angles(
    cd: float,
) -> list[float]:
    """
    Generate the eight requested hue transformations.

    LEFT:

        -CD
        -3/4 CD
        -1/2 CD
        -1/4 CD

    RIGHT:

        +1/4 CD
        +1/2 CD
        +3/4 CD
        +CD

    Thus the six intermediate points are evenly spaced
    between the original hue and +/-CD.
    """

    fractions = (
        -1.00,
        -0.75,
        -0.50,
        -0.25,
        +0.25,
        +0.50,
        +0.75,
        +1.00,
    )

    return [
        cd * fraction
        for fraction in fractions
    ]


def transform_splotches(
    rgb: np.ndarray,
    splotch_union: np.ndarray,
    hue_delta_deg: float,
    value_delta: float,
) -> np.ndarray:
    """
    Apply ONE transformation to ALL selected splotches.

    The transformation does NOT replace the splotch with
    one solid color.

    Instead:

        H_new = H_old + hue_delta
        V_new = V_old + value_delta

    Therefore differences between pixels remain.

    OpenCV's floating-point HSV representation uses:

        H = 0...360 degrees
        S = 0...1
        V = 0...1
    """

    rgb_float = (
        rgb.astype(np.float32)
        / 255.0
    )

    hsv = cv2.cvtColor(
        rgb_float,
        cv2.COLOR_RGB2HSV,
    )

    mask = splotch_union

    # ------------------------------------
    # CD: movement around the color wheel
    # ------------------------------------

    hsv[..., 0][mask] = (
        hsv[..., 0][mask]
        + hue_delta_deg
    ) % 360.0

    # ------------------------------------
    # CV: vertical movement on HSV cylinder
    # ------------------------------------

    hsv[..., 2][mask] = np.clip(
        hsv[..., 2][mask]
        + value_delta,
        0.0,
        1.0,
    )

    transformed = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2RGB,
    )

    transformed = np.clip(
        np.rint(
            transformed * 255.0
        ),
        0,
        255,
    ).astype(np.uint8)

    return transformed


def make_variants(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    cd: float,
    cv: float,
):
    """
    Make all 8 transformations.

    Every output image gets:

        one hue transformation
        one randomly selected CV displacement

    That exact transformation is then applied to every
    selected splotch in that image.
    """

    union = np.zeros(
        rgb.shape[:2],
        dtype=bool,
    )

    for mask in masks:
        union |= mask

    # CV interpretation:
    #
    # CV = 0
    #     no vertical displacement
    #
    # CV = 20
    #     V displacement can be anywhere from -0.20 to +0.20
    #
    # CV = 100
    #     V displacement can be anywhere from -1.0 to +1.0

    max_value_delta = (
        cv / 100.0
    )

    variants = []
    labels = []

    for angle in transformation_angles(cd):

        value_delta = random.uniform(
            -max_value_delta,
            +max_value_delta,
        )

        output = transform_splotches(
            rgb,
            union,
            angle,
            value_delta,
        )

        variants.append(
            Image.fromarray(output)
        )

        labels.append(
            f"Hue {angle:+.1f}° · "
            f"V {value_delta:+.2f}"
        )

    return variants, labels


# ============================================================
# 3 x 3 DISPLAY
# ============================================================

def data_uri(
    jpeg_bytes: bytes,
) -> str:

    encoded = base64.b64encode(
        jpeg_bytes
    ).decode("ascii")

    return (
        "data:image/jpeg;base64,"
        + encoded
    )


def render_grid(
    image_bytes_list: list[bytes],
    labels: list[str],
) -> None:
    """
    Custom HTML grid.

    height: 22vh means three image rows occupy roughly
    66% of the viewport height, allowing all nine images
    to remain visible together on a typical laptop.
    """

    cards = []

    for data, label in zip(
        image_bytes_list,
        labels,
    ):

        cards.append(
            f"""
            <div class="img-card">

                <img
                    src="{data_uri(data)}"
                    alt="{html.escape(label)}"
                >

                <div class="img-label">
                    {html.escape(label)}
                </div>

            </div>
            """
        )

    st.markdown(
        f"""
        <style>

            .splotch-grid {{
                display: grid;
                grid-template-columns:
                    repeat(3, minmax(0, 1fr));

                gap: 8px;
                width: 100%;
            }}

            .img-card {{
                min-width: 0;
                text-align: center;
            }}

            .img-card img {{
                width: 100%;
                height: 22vh;
                min-height: 120px;

                object-fit: contain;

                display: block;
            }}

            .img-label {{
                font-size: 0.78rem;
                line-height: 1.1;

                margin-top: 2px;

                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

        </style>

        <div class="splotch-grid">
            {''.join(cards)}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SESSION STATE
# ============================================================

if "image_bytes" not in st.session_state:
    st.session_state.image_bytes = None
    st.session_state.image_source = None


if "grid_images" not in st.session_state:
    st.session_state.grid_images = None
    st.session_state.grid_labels = None


# ============================================================
# PART 1
# IMAGE SOURCE INTERFACE
# ============================================================

st.title("Color Splotch Explorer")

st.subheader("1. Choose an image")


# ------------------------------------------------------------
# Upload / direct path
# ------------------------------------------------------------

upload_col, path_col = st.columns(2)


with upload_col:

    uploaded = st.file_uploader(
        "Upload an image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp",
        ],
    )

    use_upload = st.button(
        "Use uploaded image",
        disabled=uploaded is None,
        use_container_width=True,
    )

    if use_upload:

        try:

            raw = uploaded.getvalue()

            # Validate it.
            decode_image(raw)

            st.session_state.image_bytes = raw

            st.session_state.image_source = (
                f"Uploaded: {uploaded.name}"
            )

            # Old transformed images are no longer relevant.
            st.session_state.grid_images = None

        except Exception as exc:

            st.error(
                f"Could not read uploaded image: {exc}"
            )


with path_col:

    local_path = st.text_input(
        "Local/server image path",
        placeholder=(
            r"C:\Users\you\Pictures\image.jpg "
            r"or /home/you/image.jpg"
        ),
    )

    load_path = st.button(
        "Load path",
        use_container_width=True,
    )

    if load_path:

        try:

            path = Path(
                local_path
            ).expanduser()

            raw = path.read_bytes()

            decode_image(raw)

            st.session_state.image_bytes = raw

            st.session_state.image_source = (
                f"Path: {path}"
            )

            st.session_state.grid_images = None

        except Exception as exc:

            st.error(
                f"Could not load that path: {exc}"
            )


# ------------------------------------------------------------
# Internet query / random image
# ------------------------------------------------------------

query_col, random_col = st.columns(
    [4, 1]
)


with query_col:

    query = st.text_input(
        "Search Wikimedia Commons",
        placeholder=(
            "e.g. red fox in snow, "
            "Tokyo street, sailboat"
        ),
    )

    search_pressed = st.button(
        "Search for image",
        use_container_width=True,
    )

    if search_pressed:

        if not query.strip():

            st.warning(
                "Enter a search query first."
            )

        else:

            try:

                raw, title = search_commons(
                    query.strip()
                )

                st.session_state.image_bytes = raw

                st.session_state.image_source = (
                    f"Wikimedia Commons: {title}"
                )

                st.session_state.grid_images = None

            except Exception as exc:

                st.error(
                    f"Image search failed: {exc}"
                )


with random_col:

    # Vertical alignment with query controls.
    st.write("")
    st.write("")

    random_pressed = st.button(
        "Random image",
        use_container_width=True,
    )

    if random_pressed:

        try:

            raw, label = random_picsum()

            st.session_state.image_bytes = raw

            st.session_state.image_source = label

            st.session_state.grid_images = None

        except Exception as exc:

            st.error(
                f"Random image request failed: {exc}"
            )


if st.session_state.image_source:

    st.caption(
        "Current image: "
        + st.session_state.image_source
    )

else:

    st.info(
        "Choose an image above before pressing Display."
    )


# ============================================================
# PART 2
# PARAMETER INTERFACE
# ============================================================

st.subheader("2. Parameters")


with st.form("display_controls"):

    c1, c2, c3, c4, c5 = st.columns(
        [
            1.25,
            1.15,
            1.15,
            1.15,
            0.90,
        ]
    )


    with c1:

        sensitivity = st.number_input(
            "Edge sensitivity",
            min_value=0.0,
            max_value=100.0,
            value=55.0,
            step=1.0,
            help=(
                "Higher values detect more "
                "and lower-contrast edges."
            ),
        )


    with c2:

        cd = st.number_input(
            "Color-distance CD (°)",
            min_value=0.0,
            max_value=179.0,
            value=60.0,
            step=1.0,
        )


    with c3:

        cv = st.number_input(
            "Color-variation CV",
            min_value=0.0,
            max_value=100.0,
            value=15.0,
            step=1.0,
            help=(
                "Maximum +/- vertical displacement "
                "in HSV Value."
            ),
        )


    with c4:

        ns = st.number_input(
            "Number of splotches NS",
            min_value=1,
            max_value=50,
            value=6,
            step=1,
        )


    with c5:

        st.write("")
        st.write("")

        display_pressed = (
            st.form_submit_button(
                "Display",
                use_container_width=True,
            )
        )


# ============================================================
# PART 3
# GENERATE THE NINE IMAGES
# ============================================================

if display_pressed:

    if st.session_state.image_bytes is None:

        st.error(
            "Choose an image first."
        )

    else:

        try:

            # ------------------------------------------------
            # Load original
            # ------------------------------------------------

            original = decode_image(
                st.session_state.image_bytes
            )

            original = resize_for_processing(
                original
            )

            rgb = np.asarray(
                original,
                dtype=np.uint8,
            )


            # ------------------------------------------------
            # Detect edges
            # ------------------------------------------------

            edges = canny_edges(
                rgb,
                float(sensitivity),
            )


            # ------------------------------------------------
            # Pick random splotches
            # ------------------------------------------------

            masks = choose_splotches(
                rgb,
                edges,
                int(ns),
            )


            if not masks:

                raise RuntimeError(
                    "No suitable splotches were found. "
                    "Try lowering edge sensitivity or "
                    "using an image with larger continuous "
                    "regions."
                )


            if len(masks) < int(ns):

                st.warning(
                    f"Requested {int(ns)} splotches, "
                    f"but only {len(masks)} suitable "
                    "non-overlapping regions were found."
                )


            # ------------------------------------------------
            # Generate eight transformations
            # ------------------------------------------------

            variants, variant_labels = make_variants(
                rgb,
                masks,
                float(cd),
                float(cv),
            )


            # ------------------------------------------------
            # Put ORIGINAL in center:
            #
            #     T1 T2 T3
            #     T4 O  T5
            #     T6 T7 T8
            # ------------------------------------------------

            grid_images = [

                variants[0],
                variants[1],
                variants[2],

                variants[3],
                original,
                variants[4],

                variants[5],
                variants[6],
                variants[7],
            ]


            grid_labels = [

                variant_labels[0],
                variant_labels[1],
                variant_labels[2],

                variant_labels[3],
                "Original",
                variant_labels[4],

                variant_labels[5],
                variant_labels[6],
                variant_labels[7],
            ]


            # Store output so it remains visible after
            # Streamlit reruns the script.
            st.session_state.grid_images = [

                image_to_jpeg_bytes(image)

                for image in grid_images
            ]

            st.session_state.grid_labels = (
                grid_labels
            )


        except Exception as exc:

            st.error(
                f"Processing failed: {exc}"
            )


# ============================================================
# DISPLAY RESULT
# ============================================================

if st.session_state.grid_images:

    st.subheader("3. Result")

    render_grid(
        st.session_state.grid_images,
        st.session_state.grid_labels,
    )
