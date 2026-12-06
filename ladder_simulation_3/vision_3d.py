import numpy as np
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix, get_camera_extrinsic_matrix, get_real_depth_map

class RGBDLocalizer:
    """Estimates 3D world coordinates directly from robosuite RGB-D camera pixels (no ground-truth state)."""
    def __init__(self, env, camera_name="agentview", height=256, width=256):
        self.env = env
        self.cam = camera_name
        self.H = height
        self.W = width
        self.K = get_camera_intrinsic_matrix(env.sim, camera_name, height, width)
        self.K_inv = np.linalg.inv(self.K)

    def _backproject_mask(self, mask, depth_m, half_extent_m=0.020):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        u = float(np.median(xs))
        v = float(np.median(ys))
        # Surface depth + object half-thickness along camera ray -> volumetric 3D center
        z = float(np.median(depth_m[ys, xs])) + half_extent_m
        cam_pt = self.K_inv @ np.array([u * z, v * z, z], dtype=np.float64)
        cam_hom = np.append(cam_pt, 1.0)
        T_world_cam = get_camera_extrinsic_matrix(self.env.sim, self.cam)
        world_pt = (T_world_cam @ cam_hom)[:3]
        return world_pt



    def locate_cube(self, obs, color="red"):
        rgb = obs[f"{self.cam}_image"]          # [H, W, 3] uint8 (MuJoCo renders upside-down vertically)
        depth_raw = obs[f"{self.cam}_depth"]    # [H, W, 1] float in [0, 1]
        rgb = np.flipud(rgb)
        depth_m = get_real_depth_map(self.env.sim, np.flipud(depth_raw[:, :, 0]))

        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)

        if color == "red":
            mask = (r > 130) & (r > 1.6 * g) & (r > 1.6 * b)
        elif color == "green":
            mask = (g > 120) & (g > 1.5 * r) & (g > 1.5 * b)
        else:
            mask = (r + g + b) > 100

        pt = self._backproject_mask(mask, depth_m)
        return pt
