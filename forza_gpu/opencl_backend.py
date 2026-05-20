from __future__ import annotations

import math

import numpy as np


KERNEL_SOURCE = r"""
inline int inside_ellipse(float px, float py, float cx, float cy, float rx, float ry, float cos_a, float sin_a)
{
    float dx = px - cx;
    float dy = py - cy;
    float lx = dx * cos_a + dy * sin_a;
    float ly = -dx * sin_a + dy * cos_a;
    return ((lx * lx) / (rx * rx) + (ly * ly) / (ry * ry)) <= 1.0f;
}

__kernel void score_candidates(
    __global const uchar *target,
    __global const uchar *current,
    const int width,
    const int height,
    const int alpha,
    __global const float *candidates,
    __global float *scores,
    __global uchar *colors)
{
    int gid = get_global_id(0);
    float cx = candidates[gid * 5 + 0];
    float cy = candidates[gid * 5 + 1];
    float rx = fmax(candidates[gid * 5 + 2], 1.0f);
    float ry = fmax(candidates[gid * 5 + 3], 1.0f);
    float angle = candidates[gid * 5 + 4] * 0.017453292519943295f;
    float cos_a = cos(angle);
    float sin_a = sin(angle);
    float radius = fmax(rx, ry) + 2.0f;
    int x0 = max(0, (int)floor(cx - radius));
    int y0 = max(0, (int)floor(cy - radius));
    int x1 = min(width, (int)ceil(cx + radius));
    int y1 = min(height, (int)ceil(cy + radius));

    float total_r = 0.0f;
    float total_g = 0.0f;
    float total_b = 0.0f;
    float weight_sum = 0.0f;
    int coverage = 0;

    for(int y = y0; y < y1; y++) {
        for(int x = x0; x < x1; x++) {
            if(!inside_ellipse((float)x + 0.5f, (float)y + 0.5f, cx, cy, rx, ry, cos_a, sin_a)) {
                continue;
            }
            int idx = (y * width + x) * 4;
            float weight = ((float)target[idx + 3]) / 255.0f;
            total_r += ((float)target[idx + 0]) * weight;
            total_g += ((float)target[idx + 1]) * weight;
            total_b += ((float)target[idx + 2]) * weight;
            weight_sum += weight;
            coverage++;
        }
    }

    if(coverage == 0 || weight_sum < 0.5f) {
        scores[gid] = INFINITY;
        colors[gid * 4 + 0] = 0;
        colors[gid * 4 + 1] = 0;
        colors[gid * 4 + 2] = 0;
        colors[gid * 4 + 3] = 0;
        return;
    }

    float color_r = clamp(rint(total_r / weight_sum), 0.0f, 255.0f);
    float color_g = clamp(rint(total_g / weight_sum), 0.0f, 255.0f);
    float color_b = clamp(rint(total_b / weight_sum), 0.0f, 255.0f);
    float color_a = (float)alpha;
    colors[gid * 4 + 0] = (uchar)color_r;
    colors[gid * 4 + 1] = (uchar)color_g;
    colors[gid * 4 + 2] = (uchar)color_b;
    colors[gid * 4 + 3] = (uchar)alpha;

    float blend = ((float)alpha) / 255.0f;
    float inv_blend = 1.0f - blend;
    float delta = 0.0f;

    for(int y = y0; y < y1; y++) {
        for(int x = x0; x < x1; x++) {
            if(!inside_ellipse((float)x + 0.5f, (float)y + 0.5f, cx, cy, rx, ry, cos_a, sin_a)) {
                continue;
            }
            int idx = (y * width + x) * 4;
            float tr = (float)target[idx + 0];
            float tg = (float)target[idx + 1];
            float tb = (float)target[idx + 2];
            float ta = (float)target[idx + 3];
            float br = (float)current[idx + 0];
            float bg = (float)current[idx + 1];
            float bb = (float)current[idx + 2];
            float ba = (float)current[idx + 3];
            float ar = br * inv_blend + color_r * blend;
            float ag = bg * inv_blend + color_g * blend;
            float ab = bb * inv_blend + color_b * blend;
            float aa = ba * inv_blend + color_a * blend;
            float dbr = tr - br;
            float dbg = tg - bg;
            float dbb = tb - bb;
            float dba = ta - ba;
            float dar = tr - ar;
            float dag = tg - ag;
            float dab = tb - ab;
            float daa = ta - aa;
            delta += dar * dar + dag * dag + dab * dab + daa * daa;
            delta -= dbr * dbr + dbg * dbg + dbb * dbb + dba * dba;
        }
    }

    scores[gid] = delta;
}

__kernel void apply_ellipse(
    __global uchar *current,
    const int width,
    const int height,
    const int alpha,
    const float cx,
    const float cy,
    const float rx,
    const float ry,
    const float angle_degrees,
    const int x0,
    const int y0,
    __global const uchar *color)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    int x = x0 + lx;
    int y = y0 + ly;
    if(x < 0 || y < 0 || x >= width || y >= height) {
        return;
    }

    float angle = angle_degrees * 0.017453292519943295f;
    float cos_a = cos(angle);
    float sin_a = sin(angle);
    if(!inside_ellipse((float)x + 0.5f, (float)y + 0.5f, cx, cy, fmax(rx, 1.0f), fmax(ry, 1.0f), cos_a, sin_a)) {
        return;
    }

    float blend = ((float)alpha) / 255.0f;
    float inv_blend = 1.0f - blend;
    int idx = (y * width + x) * 4;
    current[idx + 0] = (uchar)clamp(rint(((float)current[idx + 0]) * inv_blend + ((float)color[0]) * blend), 0.0f, 255.0f);
    current[idx + 1] = (uchar)clamp(rint(((float)current[idx + 1]) * inv_blend + ((float)color[1]) * blend), 0.0f, 255.0f);
    current[idx + 2] = (uchar)clamp(rint(((float)current[idx + 2]) * inv_blend + ((float)color[2]) * blend), 0.0f, 255.0f);
    current[idx + 3] = (uchar)clamp(rint(((float)current[idx + 3]) * inv_blend + ((float)color[3]) * blend), 0.0f, 255.0f);
}
"""


class OpenClBackend:
    name = "opencl"

    def __init__(self, target: np.ndarray, initial: np.ndarray, alpha: int = 255, device_index: int | None = None):
        import pyopencl as cl

        self.cl = cl
        self.target = np.ascontiguousarray(target.astype(np.uint8))
        self.initial = np.ascontiguousarray(initial.astype(np.uint8))
        self.height, self.width, _ = self.target.shape
        self.alpha = int(alpha)

        devices = list_opencl_devices()
        if not devices:
            raise RuntimeError("No OpenCL devices found")
        if device_index is None:
            selected = next((item for item in devices if "GPU" in item["type"]), devices[0])
        else:
            selected = devices[device_index]
        self.device_info = selected
        self.context = cl.Context([selected["device"]])
        self.queue = cl.CommandQueue(self.context)
        self.program = cl.Program(self.context, KERNEL_SOURCE).build()
        self.score_kernel = cl.Kernel(self.program, "score_candidates")
        self.apply_kernel = cl.Kernel(self.program, "apply_ellipse")
        flags = cl.mem_flags
        self.target_buf = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=self.target.ravel())
        self.current_buf = cl.Buffer(self.context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=self.initial.ravel())

    def score_candidates(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cl = self.cl
        candidates = np.ascontiguousarray(candidates.astype(np.float32))
        count = len(candidates)
        scores = np.empty((count,), dtype=np.float32)
        colors = np.empty((count, 4), dtype=np.uint8)
        flags = cl.mem_flags
        cand_buf = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=candidates.ravel())
        score_buf = cl.Buffer(self.context, flags.WRITE_ONLY, scores.nbytes)
        color_buf = cl.Buffer(self.context, flags.WRITE_ONLY, colors.nbytes)
        self.score_kernel(
            self.queue,
            (count,),
            None,
            self.target_buf,
            self.current_buf,
            np.int32(self.width),
            np.int32(self.height),
            np.int32(self.alpha),
            cand_buf,
            score_buf,
            color_buf,
        )
        cl.enqueue_copy(self.queue, scores, score_buf)
        cl.enqueue_copy(self.queue, colors, color_buf)
        self.queue.finish()
        return scores, colors

    def apply_shape(self, candidate: np.ndarray, color: np.ndarray) -> None:
        cl = self.cl
        cx, cy, rx, ry, angle = [float(v) for v in candidate]
        radius = max(rx, ry) + 2.0
        x0 = max(0, int(math.floor(cx - radius)))
        y0 = max(0, int(math.floor(cy - radius)))
        x1 = min(self.width, int(math.ceil(cx + radius)))
        y1 = min(self.height, int(math.ceil(cy + radius)))
        if x1 <= x0 or y1 <= y0:
            return

        color = np.ascontiguousarray(color.astype(np.uint8))
        color_buf = cl.Buffer(self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=color)
        self.apply_kernel(
            self.queue,
            (x1 - x0, y1 - y0),
            None,
            self.current_buf,
            np.int32(self.width),
            np.int32(self.height),
            np.int32(self.alpha),
            np.float32(cx),
            np.float32(cy),
            np.float32(rx),
            np.float32(ry),
            np.float32(angle),
            np.int32(x0),
            np.int32(y0),
            color_buf,
        )
        self.queue.finish()

    def read_current(self) -> np.ndarray:
        out = np.empty_like(self.initial)
        self.cl.enqueue_copy(self.queue, out.ravel(), self.current_buf)
        self.queue.finish()
        return out


def list_opencl_devices() -> list[dict[str, object]]:
    import pyopencl as cl

    devices: list[dict[str, object]] = []
    for platform in cl.get_platforms():
        for device in platform.get_devices():
            devices.append(
                {
                    "platform": platform.name,
                    "name": device.name,
                    "type": cl.device_type.to_string(device.type),
                    "global_mem": int(device.global_mem_size),
                    "device": device,
                }
            )
    return devices
