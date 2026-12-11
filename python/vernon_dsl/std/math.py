"""Portable 3D math built on Pure SSA `Vector` / `Matrix` and core intrinsics."""

from __future__ import annotations

from typing import Optional

import vernon_dsl as vd
from vernon_dsl import Matrix, Vector, f32, f64


@vd.struct
class Quat:
    x: f32
    y: f32
    z: f32
    w: f32


@vd.struct
class AABB:
    min_p: Vector[f32, 3]
    max_p: Vector[f32, 3]


@vd.struct
class Ray:
    origin: Vector[f32, 3]
    direction: Vector[f32, 3]


@vd.func(shared=True)
def lerp(a: f32, b: f32, t: f32) -> f32:
    return a + (b - a) * t


@vd.func(shared=True)
def smoothstep(edge0: f32, edge1: f32, x: f32) -> f32:
    if edge1 == edge0:
        return f32(0.0) if x < edge0 else f32(1.0)
    t: f32 = vd.clamp((x - edge0) / (edge1 - edge0), f32(0.0), f32(1.0))
    return t * t * (f32(3.0) - f32(2.0) * t)


@vd.func(shared=True)
def quat_identity() -> Quat:
    return Quat(x=f32(0.0), y=f32(0.0), z=f32(0.0), w=f32(1.0))


@vd.func(shared=True)
def quat_from_axis_angle(axis: Vector[f32, 3], radians: f32) -> Quat:
    length: f32 = vd.norm(axis)
    n: Vector[f32, 3] = vd.tensor.zeros(f32, (3,)) if length <= f32(1e-7) else axis / length
    half: f32 = radians * f32(0.5)
    s: f32 = vd.sin(half)
    c: f32 = vd.cos(half)
    return Quat(x=n[0] * s, y=n[1] * s, z=n[2] * s, w=c)


@vd.func(shared=True)
def quat_norm(q: Quat) -> Quat:
    length: f32 = vd.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if length <= f32(1e-7):
        return quat_identity()
    inv: f32 = f32(1.0) / length
    return Quat(x=q.x * inv, y=q.y * inv, z=q.z * inv, w=q.w * inv)


@vd.func(shared=True)
def quat_mul(a: Quat, b: Quat) -> Quat:
    return Quat(
        x=a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y=a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z=a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        w=a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )


@vd.func(shared=True)
def quat_rotate(q: Quat, v: Vector[f32, 3]) -> Vector[f32, 3]:
    qv: Vector[f32, 3] = Vector([q.x, q.y, q.z])
    t: Vector[f32, 3] = vd.cross(qv, v) * f32(2.0)
    return v + t * q.w + vd.cross(qv, t)


@vd.func(shared=True)
def quat_slerp(a: Quat, b: Quat, t: f32) -> Quat:
    dot: f32 = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    bx: f32 = b.x
    by: f32 = b.y
    bz: f32 = b.z
    bw: f32 = b.w
    if dot < f32(0.0):
        dot = -dot
        bx = -bx
        by = -by
        bz = -bz
        bw = -bw
    if dot > f32(0.9995):
        return quat_norm(
            Quat(
                x=lerp(a.x, bx, t),
                y=lerp(a.y, by, t),
                z=lerp(a.z, bz, t),
                w=lerp(a.w, bw, t),
            )
        )
    theta: f32 = vd.acos(vd.clamp(dot, f32(-1.0), f32(1.0)))
    sin_t: f32 = vd.sin(theta)
    w0: f32 = vd.sin((f32(1.0) - t) * theta) / sin_t
    w1: f32 = vd.sin(t * theta) / sin_t
    return Quat(
        x=a.x * w0 + bx * w1,
        y=a.y * w0 + by * w1,
        z=a.z * w0 + bz * w1,
        w=a.w * w0 + bw * w1,
    )


@vd.func(shared=True)
def aabb_contains(box: AABB, p: Vector[f32, 3]) -> bool:
    return (
        p[0] >= box.min_p[0]
        and p[0] <= box.max_p[0]
        and p[1] >= box.min_p[1]
        and p[1] <= box.max_p[1]
        and p[2] >= box.min_p[2]
        and p[2] <= box.max_p[2]
    )


@vd.func(shared=True)
def aabb_intersects(a: AABB, b: AABB) -> bool:
    return (
        a.min_p[0] <= b.max_p[0]
        and a.max_p[0] >= b.min_p[0]
        and a.min_p[1] <= b.max_p[1]
        and a.max_p[1] >= b.min_p[1]
        and a.min_p[2] <= b.max_p[2]
        and a.max_p[2] >= b.min_p[2]
    )


@vd.func(shared=True)
def ray_at(ray: Ray, t: f32) -> Vector[f32, 3]:
    return ray.origin + ray.direction * t


@vd.host
def _slab_axis(origin: f32, direction: f32, bmin: f32, bmax: f32, tmin: f32, tmax: f32) -> Optional[vd.Tuple[f32, f32]]:
    if vd.abs(direction) < f32(1e-7):
        if origin < bmin or origin > bmax:
            return None
        return (tmin, tmax)
    inv: f32 = f32(1.0) / direction
    t0: f32 = (bmin - origin) * inv
    t1: f32 = (bmax - origin) * inv
    if t0 > t1:
        tmp: f32 = t0
        t0 = t1
        t1 = tmp
    lo: f32 = t0 if t0 > tmin else tmin
    hi: f32 = t1 if t1 < tmax else tmax
    if hi < lo:
        return None
    return (lo, hi)


@vd.host
def ray_aabb_hit(ray: Ray, box: AABB) -> Optional[f32]:
    sx: Optional[vd.Tuple[f32, f32]] = _slab_axis(
        ray.origin[0], ray.direction[0], box.min_p[0], box.max_p[0], f32(0.0), f32(1e30)
    )
    if sx is None:
        return None
    sy: Optional[vd.Tuple[f32, f32]] = _slab_axis(
        ray.origin[1], ray.direction[1], box.min_p[1], box.max_p[1], sx[0], sx[1]
    )
    if sy is None:
        return None
    sz: Optional[vd.Tuple[f32, f32]] = _slab_axis(
        ray.origin[2], ray.direction[2], box.min_p[2], box.max_p[2], sy[0], sy[1]
    )
    if sz is None:
        return None
    return sz[0]


@vd.func(shared=True)
def y_up_rotation_mat3(yaw: f64) -> Matrix[f64, 3, 3]:
    """3x3 rotation placing a Y-up mesh into a Z-up frame at heading `yaw`."""
    c: f64 = vd.cos(yaw)
    s: f64 = vd.sin(yaw)
    return Matrix([[c, 0.0, s], [s, 0.0, -c], [0.0, 1.0, 0.0]])


@vd.host
def y_up_transform(pos: Vector[f32, 3], yaw: f32, scale: f32 = f32(1.0)) -> Matrix[f32, 4, 4]:
    c: f32 = vd.cos(yaw) * scale
    s: f32 = vd.sin(yaw) * scale
    return Matrix(
        [
            [c, f32(0.0), s, pos[0]],
            [f32(0.0), scale, f32(0.0), pos[1]],
            [-s, f32(0.0), c, pos[2]],
            [f32(0.0), f32(0.0), f32(0.0), f32(1.0)],
        ]
    )
