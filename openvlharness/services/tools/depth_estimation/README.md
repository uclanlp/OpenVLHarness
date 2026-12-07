# DA3 depth and camera server

One DA3 process provides `POST /v1/depth` for a single image and `POST /v1/pose`
for an ordered sequence of at least two images. Both wrappers must point at
that same process for the paper setup.

```bash
python -m venv /path/to/envs/da3
source /path/to/envs/da3/bin/activate
bash openvlharness/services/tools/depth_estimation/install.sh
CUDA_VISIBLE_DEVICES=0 bash openvlharness/services/tools/depth_estimation/run_depth_estimation_server.sh
```

The installer pins the tested DA3 source commit and Torch 2.10.0/Torchvision
0.25.0 CUDA 12.8 wheels. It installs upstream DA3 dependencies, NumPy below 2
and the HTTP/plotting dependencies. Gaussian-splat rendering (`gsplat`) and the
Gradio application extra are not needed by these depth/pose endpoints.
The install script has not yet been verified from a clean environment.

The equivalent installed-package command and health check are:

```bash
python -m uvicorn openvlharness.services.tools.depth_estimation.server:app --host 127.0.0.1 --port 8087
curl --fail http://127.0.0.1:8087/health
```

| Raw-process variable | Default |
| --- | --- |
| `DEPTH_ESTIMATION_MODEL_ID` | `depth-anything/DA3NESTED-GIANT-LARGE` |
| `DEPTH_ESTIMATION_DEVICE` | `auto` |
| `DEPTH_ESTIMATION_HOST` / `DEPTH_ESTIMATION_PORT` | `127.0.0.1` / `8087` |
| `DEPTH_ESTIMATION_COLORMAP` | `inferno` |
| `DEPTH_ESTIMATION_BACKEND` | `da3` (or `vggt_omega`, below) |

`DEPTH_ESTIMATION_MODEL_ID` may identify a locally downloaded checkpoint
directory. The checked-in default supplies depth in meters. Preserve its
checkpoint for comparisons; substituting another DA3 variant can change units.
Raw depth is base64 float32 plus its shape; intrinsics and world-to-camera
extrinsics retain image order. Pose uses the first supplied image as reference
when the router creates camera-motion evidence.

## Optional VGGT-Omega backend

The same server can run [VGGT-Omega](https://github.com/facebookresearch/vggt-omega)
instead of DA3 for both endpoints. DA3 stays the default and the paper setup.

```bash
DEPTH_ESTIMATION_BACKEND=vggt_omega bash openvlharness/services/tools/depth_estimation/install.sh
CUDA_VISIBLE_DEVICES=0 DEPTH_ESTIMATION_BACKEND=vggt_omega \
  bash openvlharness/services/tools/depth_estimation/run_depth_estimation_server.sh
```

The installer adds the `vggt_omega` package at the tested commit to the DA3
environment. The checkpoint `facebook/VGGT-Omega` is gated: accept its terms on
Hugging Face and log in (or set `HF_TOKEN`) before the first start, which
downloads `vggt_omega_1b_512.pt` (4.6 GB).

| Raw-process variable | Default |
| --- | --- |
| `DEPTH_ESTIMATION_MODEL_ID` | `facebook/VGGT-Omega` |
| `VGGT_OMEGA_CHECKPOINT` | `vggt_omega_1b_512.pt`: a file in that repository, or a local path |
| `VGGT_OMEGA_RESOLUTION` | `512` (tokens per image follow the 512-pixel checkpoint) |

**Units.** VGGT-Omega scales each request's scene to unit average point
distance, so its depth and camera translations are relative, not meters.
`/v1/depth` and `/v1/pose` report this as `depth_units` and `translation_units`
(`meters` for DA3, `relative` for VGGT-Omega), and the router passes it on: the
depth evidence and the camera summary tell the model the values are relative
scene units, and the camera summary calls a movement salient from 0.5 units
instead of 1 meter. Use DA3 when questions need absolute distances or sizes.

**Images.** Images wider than 2:1 or taller than 1:2 are padded (not cropped)
into that range, then resized to about 1,024 patches of 16 pixels at the
image's aspect ratio. Depth and intrinsics are mapped back to the source
pixels, so depth always has the source image's size.

**Mixing backends.** Depth and camera read separate `server_url` values, so a
router can take depth from a DA3 server and camera poses from a VGGT-Omega
server on another port:

```yaml
services:
  tools:
    depth_estimation:
      server_url: http://127.0.0.1:8087   # DA3
    camera_trajectory:
      server_url: http://127.0.0.1:8088   # VGGT-Omega
```

VGGT-Omega code and weights are under the FAIR Noncommercial Research License
(see [third-party licenses](../../../../THIRD_PARTY_LICENSES.md)).

Install Matplotlib here for inferno depth rendering; without it the colormap
helper falls back to grayscale. The camera bird's-eye view is rendered by the
router, which needs its own Matplotlib ([router setup](../README.md)).

The tested environment reported an incompatible xFormers extension warning,
while depth and pose inference completed successfully through the available
implementation. Keep accelerator packages compatible with the selected
Torch/Python versions. The deployment notes list the
[tested versions and revisions](../README.md#tested-environment).
