# Camera trajectory wrapper

This implementation runs inside the common router and calls the same DA3 raw
process as depth estimation. Follow [DA3 setup](../depth_estimation/README.md)
and configure `services.tools.camera_trajectory.server_url` to that process.
The paper YAML shares the depth endpoint configuration.

The public tool takes ordered `image_ids`. The capability resolves them to
bytes and preserves their order. The first image is the reference camera;
numeric evidence uses +X right, +Y down, +Z forward in that reference frame.
Raw intrinsics and world-to-camera extrinsics become float32 arrays in memory.

Translations are in meters with the default DA3 server. With the optional
VGGT-Omega backend ([setup](../depth_estimation/README.md#optional-vggt-omega-backend))
they are relative scene units: the server reports `translation_units:
relative`, the summary says so, and a movement counts as salient from 0.5 units
instead of 1 meter. Rotations are unaffected.

The bird's-eye view is drawn in the **router environment** with Matplotlib
([router setup](../README.md)). No second camera GPU process is needed. The
depth/camera gate is shared within one router.
