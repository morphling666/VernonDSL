"""Deterministic PCG32 PRNG (`Pcg32`) with bit-exact Python + AOT parity."""

from __future__ import annotations

import vernon_dsl as vd
from vernon_dsl import f32, f64, i32, u32, u64


@vd.host
class Pcg32:
    state: u64 = 0x853C49E6748FEA9B
    inc: u64 = 0xDA3E39CB94B95BDB

    @vd.host
    def seed(self, initstate: u64, initseq: u64 = 1) -> None:
        st: u64 = u64(initstate)
        seq: u64 = u64(initseq)
        self.state = u64(0)
        self.inc = ((seq << u64(1)) | u64(1)) & u64(0xFFFFFFFFFFFFFFFF)
        self.next_u32()
        self.state = (self.state + st) & u64(0xFFFFFFFFFFFFFFFF)
        self.next_u32()

    @vd.host
    def next_u32(self) -> u32:
        oldstate: u64 = self.state
        self.state = (oldstate * u64(6364136223846793005) + self.inc) & u64(0xFFFFFFFFFFFFFFFF)
        xorshifted: u32 = u32((((oldstate >> u64(18)) ^ oldstate) >> u64(27)) & u64(0xFFFFFFFF))
        rot: u32 = u32((oldstate >> u64(59)) & u64(31))
        inv_rot: u32 = (u32(32) - rot) & u32(31)
        return ((xorshifted >> rot) | (xorshifted << inv_rot)) & u32(0xFFFFFFFF)

    @vd.host
    def next_i32(self, bound: i32) -> i32:
        if bound <= 0:
            return 0
        ubound: u32 = u32(bound)
        threshold: u32 = (u32(0xFFFFFFFF) - ubound + u32(1)) % ubound
        while True:
            r: u32 = self.next_u32()
            if r >= threshold:
                return i32(r % ubound)
        return 0

    @vd.host
    def next_range(self, low: i32, high: i32) -> i32:
        if high <= low:
            return low
        return low + self.next_i32(high - low)

    @vd.host
    def next_int(self, low: i32, high: i32) -> i32:
        """Inclusive uniform integer in `[low, high]`."""
        if high <= low:
            return low
        return low + self.next_i32(high - low + 1)

    @vd.host
    def next_f32(self) -> f32:
        # 24-bit mantissa precision in [0.0, 1.0)
        bits: u32 = self.next_u32() >> u32(8)
        return f32(bits) * f32(1.0 / 16777216.0)

    @vd.host
    def next_f64(self) -> f64:
        # 53-bit precision uniform float in [0.0, 1.0)
        hi: u64 = u64(self.next_u32() >> u32(5))
        lo: u64 = u64(self.next_u32() >> u32(6))
        return f64((hi << u64(26)) | lo) * (1.0 / 9007199254740992.0)

    @vd.host
    def chance(self, p: f32) -> bool:
        if p <= f32(0.0):
            return False
        if p >= f32(1.0):
            return True
        return self.next_f32() < p

    @vd.host
    def shuffle_i32(self, xs: list[i32]) -> None:
        n: i32 = len(xs)
        i: i32 = n - 1
        while i > 0:
            j: i32 = self.next_i32(i + 1)
            tmp: i32 = xs[i]
            xs[i] = xs[j]
            xs[j] = tmp
            i -= 1
