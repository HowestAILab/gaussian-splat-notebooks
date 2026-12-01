"""Helpers for the guest lecture notebooks: reading, rendering and writing splats.

Notebook 2 writes the same functions out and explains them; here they are together,
so notebook 3 can focus on the comparison.
"""

import urllib.request
from pathlib import Path

import numpy as np
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
SH_C0 = 0.28209479177387814


def download(url: str, target: Path, timeout: float = 20) -> Path:
    """Download url to target. Raises on any failure, and never leaves a half-written file."""
    print("downloading:", url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(target, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except BaseException:
        Path(target).unlink(missing_ok=True)
        raise
    return target


def read_ply(path: Path) -> dict[str, np.ndarray]:
    """A binary PLY (the vertex element only) as {property: column}."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header ends early")
            header += line
        lines = header.decode("ascii").splitlines()
        n = next(int(line.split()[2]) for line in lines if line.startswith("element vertex"))
        types = {"float": "<f4", "uchar": "u1", "double": "<f8", "int": "<i4"}
        dtype = np.dtype([(line.split()[2], types[line.split()[1]]) for line in lines if line.startswith("property")])
        data = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype)
    return {name: data[name].astype(np.float32) for name in dtype.names}


def read_spz(path: Path) -> dict[str, np.ndarray]:
    """An SPZ file (Niantic, version 2 or 3) as the same columns as a 3DGS PLY.

    SPZ is compressed: positions as 24-bit fixed point, the rest as bytes. See
    https://github.com/nianticlabs/spz. The axes stay as in the file (+Y up).
    """
    import gzip
    import struct

    raw = gzip.open(path).read()
    magic, version, n, sh_degree, frac_bits, _flags, _ = struct.unpack("<IIIBBBB", raw[:16])
    if magic != 0x5053474E or version not in (2, 3):
        raise ValueError(f"{path}: not an SPZ v2/v3 file")
    sh_dim = {0: 0, 1: 3, 2: 8, 3: 15}[sh_degree]
    off = 16

    def take(nbytes):
        nonlocal off
        chunk = np.frombuffer(raw, dtype=np.uint8, count=nbytes, offset=off)
        off += nbytes
        return chunk

    p = take(n * 9).reshape(n, 3, 3).astype(np.int32)
    pos = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    pos = np.where(pos & 0x800000, pos - (1 << 24), pos) / (1 << frac_bits)
    alpha = take(n).astype(np.float32) / 255.0
    color = (take(n * 3).reshape(n, 3).astype(np.float32) / 255.0 - 0.5) / 0.15
    scale = take(n * 3).reshape(n, 3).astype(np.float32) / 16.0 - 10.0
    if version == 2:
        xyz = take(n * 3).reshape(n, 3).astype(np.float32) / 127.5 - 1.0
        w = np.sqrt(np.clip(1.0 - (xyz**2).sum(1), 0, None))
        quat = np.c_[w, xyz]
    else:  # "smallest three": the largest component is left out
        comp = take(n * 4).view("<u4").astype(np.int64)
        largest = comp >> 30
        q = np.zeros((n, 4), dtype=np.float32)  # x, y, z, w
        mask = (1 << 9) - 1
        for i in (3, 2, 1, 0):
            sel = largest != i
            mag = (comp & mask) / mask * np.sqrt(0.5)
            neg = (comp >> 9) & 1
            q[sel, i] = np.where(neg[sel] == 1, -mag[sel], mag[sel])
            comp = np.where(sel, comp >> 10, comp)
        q[np.arange(n), largest] = np.sqrt(np.clip(1 - (q**2).sum(1), 0, None))
        quat = np.c_[q[:, 3], q[:, :3]]
    sh = (take(n * sh_dim * 3).reshape(n, sh_dim, 3).astype(np.float32) - 128.0) / 128.0

    cols = {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
            "opacity": np.log(np.clip(alpha, 1e-6, 1 - 1e-6) / np.clip(1 - alpha, 1e-6, None))}
    cols.update({f"f_dc_{i}": color[:, i] for i in range(3)})
    cols.update({f"f_rest_{c * sh_dim + j}": sh[:, j, c] for c in range(3) for j in range(sh_dim)})
    cols.update({f"scale_{i}": scale[:, i] for i in range(3)})
    cols.update({f"rot_{i}": quat[:, i] for i in range(4)})
    return {k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}


def load_splat(path: Path) -> dict[str, torch.Tensor]:
    """A splat (.ply or .spz) as tensors: means, scales (actual, not log), quats, opacities (0..1), sh (N, K, 3)."""
    ply = read_spz(path) if str(path).endswith(".spz") else read_ply(path)

    def cols(*names):
        return torch.tensor(np.stack([ply[n] for n in names], 1), device=device)

    k = sum(n.startswith("f_rest_") for n in ply) // 3
    sh0 = cols("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
    sh = sh0
    if k:
        rest = cols(*[f"f_rest_{i}" for i in range(3 * k)]).reshape(-1, 3, k).transpose(1, 2)
        sh = torch.cat([sh0, rest], 1)
    quats = cols("rot_0", "rot_1", "rot_2", "rot_3")
    return {
        "means": cols("x", "y", "z"),
        "scales": torch.exp(cols("scale_0", "scale_1", "scale_2")),
        "quats": quats / quats.norm(dim=1, keepdim=True),
        "opacities": torch.sigmoid(torch.tensor(ply["opacity"], device=device)),
        "sh": sh,
    }


def subset(g: dict, keep) -> dict:
    return {k: v[keep] for k, v in g.items()}


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Also works for rotations of ~180°, via the largest diagonal component."""
    m = R.reshape(-1, 3, 3)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cands = torch.stack([
        torch.stack([1 + t, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
        torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
        torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], m[:, 1, 2] + m[:, 2, 1]], -1),
        torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1),
    ], 1)
    best = torch.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1).argmax(-1)
    q = cands[torch.arange(len(m)), best]
    return (q / q.norm(dim=-1, keepdim=True)).reshape(*R.shape[:-2], 4)


def transform(g: dict, R: np.ndarray, t=(0.0, 0.0, 0.0), s: float = 1.0) -> dict:
    """x' = s·R·x + t, for the positions, orientations and scales of all Gaussians.

    The colour (SH) is not rotated along: that is only wrong for strongly view-dependent
    colour, and makes no difference for the comparison.
    """
    Rt = torch.tensor(np.asarray(R), dtype=torch.float32, device=device)
    out = dict(g)
    out["means"] = s * g["means"] @ Rt.T + torch.tensor(t, dtype=torch.float32, device=device)
    out["quats"] = rotmat_to_quat(Rt @ quat_to_rotmat(g["quats"]))
    out["scales"] = g["scales"] * s
    return out


def rotation(yaw_deg: float = 0.0, flip: bool = False) -> np.ndarray:
    """Turn around +Y, optionally after turning upside down first (180° around X)."""
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    if flip:
        R = R @ np.diag([1.0, -1.0, -1.0])
    return R


def orbit_camera(yaw_deg: float, pitch_deg: float, distance: float = 1.6, width=384, height=384, fov_deg=45):
    """A camera on a sphere around the origin, looking at the centre (+Y is up)."""
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    eye = distance * np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])
    z = -eye / np.linalg.norm(eye)
    x = np.cross([0, -1.0, 0], z)
    if np.linalg.norm(x) < 1e-6:  # straight from above or below
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([x, y, z])
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    return w2c, K, width, height


def render(g: dict, w2c, K, width: int, height: int, background=(1.0, 1.0, 1.0)) -> np.ndarray:
    from gsplat import rasterization  # imported here, so reading splats works without gsplat

    sh_degree = int(round(np.sqrt(g["sh"].shape[1]))) - 1
    with torch.no_grad():
        img, alpha, _ = rasterization(
            means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opacities"], colors=g["sh"],
            viewmats=torch.tensor(np.asarray(w2c), dtype=torch.float32, device=device)[None],
            Ks=torch.tensor(np.asarray(K), dtype=torch.float32, device=device)[None],
            width=width, height=height, sh_degree=sh_degree,
        )
        bg = torch.tensor(background, device=device)
        img = img[0] + (1 - alpha[0]) * bg
    return img.clamp(0, 1).cpu().numpy()


def write_splat_ply(g: dict, path: Path) -> None:
    """Back to the 3DGS layout (log scale, logit opacity, SH per colour channel)."""
    n, k = len(g["means"]), g["sh"].shape[1] - 1
    sh = g["sh"].detach().cpu().numpy()
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(3 * k)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate([
        g["means"].detach().cpu().numpy(),
        np.zeros((n, 3)),
        sh[:, 0, :],
        sh[:, 1:, :].transpose(0, 2, 1).reshape(n, 3 * k),
        torch.logit(g["opacities"].clamp(1e-6, 1 - 1e-6)).detach().cpu().numpy()[:, None],
        torch.log(g["scales"]).detach().cpu().numpy(),
        g["quats"].detach().cpu().numpy(),
    ], 1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    header += "".join(f"property float {p}\n" for p in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
    print(f"{path}: {n:,} Gaussians, {Path(path).stat().st_size / 1e6:.1f} MB")
