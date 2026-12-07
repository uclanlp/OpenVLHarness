"""Serve depth maps and ordered camera poses over FastAPI.

Importing this worker loads the configured model and allocates its device.
DEPTH_ESTIMATION_BACKEND selects the model:

- ``da3`` (default): Depth Anything 3. The default DA3NESTED-GIANT-LARGE model
  returns depth and camera translations in meters.
- ``vggt_omega``: VGGT-Omega. Its depth and camera translations are relative:
  the model scales each request's scene to unit average point distance, so
  values are comparable within one response but are not meters.

Responses report the unit as ``depth_units`` (/v1/depth) and
``translation_units`` (/v1/pose): ``meters`` or ``relative``.
"""
import base64
import io
import os
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

"""
Monocular Metric Depth: To obtain metric depth in meters from DA3METRIC-LARGE,
use metric_depth = focal * net_output / 300., where focal is the focal length in pixels
(typically the average of fx and fy from the camera intrinsic matrix K).
Note that the output from DA3NESTED-GIANT-LARGE is already in meters.
"""

_DEFAULT_MODEL_IDS = {
    "da3": "depth-anything/DA3NESTED-GIANT-LARGE",
    "vggt_omega": "facebook/VGGT-Omega",
}
BACKEND = os.getenv("DEPTH_ESTIMATION_BACKEND", "da3").strip().lower()
if BACKEND not in _DEFAULT_MODEL_IDS:
    raise ValueError(
        f"DEPTH_ESTIMATION_BACKEND must be one of {sorted(_DEFAULT_MODEL_IDS)}, got {BACKEND!r}"
    )
MODEL_ID = os.getenv("DEPTH_ESTIMATION_MODEL_ID", _DEFAULT_MODEL_IDS[BACKEND])
UNITS = "meters" if BACKEND == "da3" else "relative"
# VGGT-Omega checkpoint: a local path, or a file name in the MODEL_ID repository.
VGGT_OMEGA_CHECKPOINT = os.getenv("VGGT_OMEGA_CHECKPOINT", "vggt_omega_1b_512.pt")
VGGT_OMEGA_RESOLUTION = int(os.getenv("VGGT_OMEGA_RESOLUTION", "512"))
DEVICE_ENV = os.getenv("DEPTH_ESTIMATION_DEVICE", "auto")
COLORMAP_DEFAULT = os.getenv("DEPTH_ESTIMATION_COLORMAP", "inferno")

app = FastAPI(title=f"Depth Estimation Server ({BACKEND})", version="0.2")


def _resolve_device(device):
    """Resolve an explicit device or choose available CUDA, falling back to CPU."""
    if device and device != "auto":
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class _DA3Backend:
    """Depth Anything 3 at each image's full resolution."""

    def __init__(self, device):
        from depth_anything_3.api import DepthAnything3

        self.model = DepthAnything3.from_pretrained(MODEL_ID).to(device)

    def depth(self, pil_image):
        """Return depth [H, W], intrinsics [1, 3, 3] and extrinsics [1, 3, 4]."""
        process_res = max(pil_image.size)  # longer side (width, height)
        prediction = self.model.inference([pil_image], process_res=process_res)
        depth_map = prediction.depth[0]  # [H, W] float32
        if not isinstance(depth_map, np.ndarray):
            depth_map = depth_map.detach().cpu().numpy()
        return depth_map.astype(np.float32), prediction.intrinsics, prediction.extrinsics

    def pose(self, pil_images):
        """Return intrinsics [N, 3, 3] and world-to-camera extrinsics [N, 3, 4]."""
        process_res = max(max(img.size) for img in pil_images)
        prediction = self.model.inference(pil_images, process_res=process_res)
        return prediction.intrinsics, prediction.extrinsics


class _VGGTOmegaBackend:
    """VGGT-Omega at its training resolution, mapped back to source pixels.

    Images are padded (white, as VGGT-Omega pads mixed sizes) rather than
    center-cropped to its supported aspect range [0.5, 2.0], resized to the
    balanced token budget, and padded to a common size for one joint pass.
    Depth is cropped back and resized to each source image; intrinsics are
    re-expressed in source pixels.
    """

    PATCH = 16
    MIN_ASPECT, MAX_ASPECT = 0.5, 2.0  # height / width

    def __init__(self, device):
        from vggt_omega.models import VGGTOmega

        path = VGGT_OMEGA_CHECKPOINT
        if not os.path.isfile(path):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(MODEL_ID, path)
        model = VGGTOmega()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model = model.to(device).eval()
        self.device = device

    def _target_shape(self, aspect):
        """Balanced (height, width): about (resolution / patch)^2 patches."""
        tokens = (VGGT_OMEGA_RESOLUTION // self.PATCH) ** 2
        w_patches = max(1, int(np.round(np.sqrt(tokens / aspect))))
        h_patches = max(1, int(np.round(tokens / np.sqrt(tokens / aspect))))
        return h_patches * self.PATCH, w_patches * self.PATCH

    def _prepare(self, pil_image):
        """Pad to the supported aspect range and resize; return tensor and geometry."""
        w0, h0 = pil_image.size
        aspect = h0 / max(w0, 1)
        wp, hp = w0, h0
        if aspect < self.MIN_ASPECT:
            hp = int(round(w0 * self.MIN_ASPECT))
        elif aspect > self.MAX_ASPECT:
            wp = int(round(h0 / self.MAX_ASPECT))
        px, py = (wp - w0) // 2, (hp - h0) // 2
        if (wp, hp) != (w0, h0):
            canvas = Image.new("RGB", (wp, hp), (255, 255, 255))
            canvas.paste(pil_image, (px, py))
            pil_image = canvas
        h, w = self._target_shape(hp / wp)
        resized = pil_image.resize((w, h), Image.Resampling.BICUBIC)
        tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return tensor, {"w0": w0, "h0": h0, "wp": wp, "hp": hp, "px": px, "py": py, "w": w, "h": h}

    def _run(self, pil_images, with_depth):
        """One joint forward pass; returns per-image depth (optional), intrinsics, extrinsics."""
        from vggt_omega.utils.pose_enc import encoding_to_camera

        prepared = [self._prepare(image) for image in pil_images]
        hc = max(t.shape[1] for t, _ in prepared)
        wc = max(t.shape[2] for t, _ in prepared)
        batch = []
        for tensor, geo in prepared:
            geo["top"] = (hc - tensor.shape[1]) // 2
            geo["left"] = (wc - tensor.shape[2]) // 2
            pad = (geo["left"], wc - tensor.shape[2] - geo["left"],
                   geo["top"], hc - tensor.shape[1] - geo["top"])
            batch.append(torch.nn.functional.pad(tensor, pad, value=1.0))
        images = torch.stack(batch).to(self.device)

        with torch.inference_mode():
            predictions = self.model(images)
            extrinsics, intrinsics = encoding_to_camera(predictions["pose_enc"], (hc, wc))
            depths = []
            if with_depth:
                depth_all = predictions["depth"][0, ..., 0].float()  # [S, hc, wc]
                for i, (_, geo) in enumerate(prepared):
                    d = depth_all[i, geo["top"]:geo["top"] + geo["h"], geo["left"]:geo["left"] + geo["w"]]
                    d = torch.nn.functional.interpolate(
                        d[None, None], size=(geo["hp"], geo["wp"]), mode="bilinear", align_corners=False
                    )[0, 0]
                    d = d[geo["py"]:geo["py"] + geo["h0"], geo["px"]:geo["px"] + geo["w0"]]
                    depths.append(d.cpu().numpy().astype(np.float32))

        extrinsics = extrinsics[0].float().cpu().numpy()
        intrinsics = intrinsics[0].float().cpu().numpy()
        for i, (_, geo) in enumerate(prepared):
            sx, sy = geo["wp"] / geo["w"], geo["hp"] / geo["h"]
            k = intrinsics[i]
            k[0, 0] *= sx
            k[0, 2] = (k[0, 2] - geo["left"]) * sx - geo["px"]
            k[1, 1] *= sy
            k[1, 2] = (k[1, 2] - geo["top"]) * sy - geo["py"]
        return depths, intrinsics, extrinsics

    def depth(self, pil_image):
        """Return relative depth [H, W], intrinsics [1, 3, 3] and extrinsics [1, 3, 4]."""
        depths, intrinsics, extrinsics = self._run([pil_image], with_depth=True)
        return depths[0], intrinsics, extrinsics

    def pose(self, pil_images):
        """Return intrinsics [N, 3, 3] and world-to-camera extrinsics [N, 3, 4]."""
        _, intrinsics, extrinsics = self._run(pil_images, with_depth=False)
        return intrinsics, extrinsics


def _load_model():
    """Load the configured backend onto its resolved device and return both."""
    device = _resolve_device(DEVICE_ENV)
    backend_cls = _DA3Backend if BACKEND == "da3" else _VGGTOmegaBackend
    return backend_cls(device), device


MODEL, DEVICE = _load_model()


def _normalize_depth(depth):
    """Scale a depth array to [0, 1], returning zeros for a constant array."""
    depth_min = float(np.min(depth))
    depth_max = float(np.max(depth))
    if depth_max - depth_min < 1e-6:
        return np.zeros_like(depth, dtype=np.float32)
    return (depth - depth_min) / (depth_max - depth_min)


def _apply_colormap(depth_norm, colormap_name):
    """Return uint8 RGB depth colors and their name; use grayscale if matplotlib is unavailable."""
    colormap_name = (colormap_name or "inferno").lower()
    if colormap_name == "inferno":
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.cm as cm
        except Exception:
            colormap_name = "grayscale"
        else:
            colors = cm.get_cmap("inferno")(depth_norm)[:, :, :3]
            return (colors * 255).astype(np.uint8), "inferno"

    if colormap_name == "grayscale":
        gray = (depth_norm * 255.0).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2), "grayscale"

    raise ValueError("colormap must be inferno or grayscale")


def _encode_png(image):
    """Encode a Pillow image as PNG base64 without a data-URL prefix."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.get("/health")
def health():
    """Report readiness, backend, model ID, units, active device and the default colormap."""
    return {
        "status": "ok",
        "backend": BACKEND,
        "model_id": MODEL_ID,
        "units": UNITS,
        "device": DEVICE,
        "colormap_default": COLORMAP_DEFAULT,
    }


@app.post("/v1/depth")
async def depth(
    image: UploadFile = File(...),
    colormap: str = Form(COLORMAP_DEFAULT),
):
    """Estimate depth for one uploaded image.

    Args:
        image: Multipart image upload decoded as RGB.
        colormap: inferno or grayscale for the visualization.

    Returns:
        JSON-compatible depth metadata, float32 bytes in depth_meters_b64 (in
        depth_units: meters or relative), PNG visualization, camera matrices and
        [height, width] shape/size.

    Raises:
        HTTPException: Empty/invalid image or unsupported colormap (HTTP 400).
    """
    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="image payload is empty")
    try:
        pil_image = Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"invalid image: {exc}"
        ) from exc

    depth_map, intrinsics, extrinsics = MODEL.depth(pil_image)

    height, width = depth_map.shape
    depth_norm = _normalize_depth(depth_map)

    # Raw depth (depth_units) for programmatic use
    depth_meters_b64 = base64.b64encode(depth_map.tobytes()).decode("utf-8")

    # Colorized visualization
    try:
        colored, colormap_used = _apply_colormap(depth_norm, colormap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    depth_image = Image.fromarray(colored)
    depth_map_base64 = _encode_png(depth_image)

    return {
        "depth_meters_b64": depth_meters_b64,
        "depth_shape": [height, width],
        "depth_units": UNITS,
        "depth_map_base64": depth_map_base64,
        "intrinsics": np.asarray(intrinsics).astype(float).tolist(),
        "extrinsics": np.asarray(extrinsics).astype(float).tolist(),
        "colormap": colormap_used,
        "model_id": MODEL_ID,
        "device": DEVICE,
        "size": [height, width],
    }


@app.post("/v1/pose")
async def pose(images: List[UploadFile] = File(...)):
    """Estimate camera matrices for two or more ordered image uploads.

    Returns intrinsics, world-to-camera extrinsics (translations in
    translation_units: meters or relative), image count and source sizes in
    [height, width] order. Empty, invalid or insufficient uploads raise an
    HTTPException with status 400.
    """
    if not images or len(images) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least two images are required for camera pose estimation",
        )

    pil_images = []
    image_sizes = []
    for upload in images:
        payload = await upload.read()
        if not payload:
            raise HTTPException(
                status_code=400, detail=f"image payload is empty: {upload.filename}"
            )
        try:
            pil_image = Image.open(io.BytesIO(payload)).convert("RGB")
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"invalid image {upload.filename}: {exc}",
            ) from exc
        pil_images.append(pil_image)
        image_sizes.append([pil_image.size[1], pil_image.size[0]])  # [H, W]

    intrinsics, extrinsics = MODEL.pose(pil_images)

    return {
        "intrinsics": np.asarray(intrinsics).astype(float).tolist(),
        "extrinsics": np.asarray(extrinsics).astype(float).tolist(),
        "translation_units": UNITS,
        "num_images": len(pil_images),
        "image_sizes": image_sizes,
        "model_id": MODEL_ID,
        "device": DEVICE,
    }


def main():
    """Serve the loaded model at the configured depth-service host and port."""
    import uvicorn

    host = os.getenv("DEPTH_ESTIMATION_HOST", "127.0.0.1")
    port = int(os.getenv("DEPTH_ESTIMATION_PORT", "8087"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
