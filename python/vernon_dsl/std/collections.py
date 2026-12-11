"""HostLang collections: fixed-capacity RingBuffers and O(n log n) in-place sorts."""

from __future__ import annotations

from typing import Optional

import vernon_dsl as vd
from vernon_dsl import f32, i32


@vd.host
class RingBuffer:
    data: list[i32] = []
    head: i32 = 0
    count: i32 = 0
    capacity: i32 = 0

    @vd.host
    def init(self, capacity: i32) -> None:
        self.data.clear()
        self.head = 0
        self.count = 0
        self.capacity = capacity if capacity > 0 else 0
        for _ in range(self.capacity):
            self.data.append(0)

    @vd.host
    def clear(self) -> None:
        self.head = 0
        self.count = 0

    @vd.host
    def size(self) -> i32:
        return self.count

    @vd.host
    def push(self, value: i32) -> None:
        if self.capacity <= 0:
            return
        if self.count < self.capacity:
            tail: i32 = (self.head + self.count) % self.capacity
            self.data[tail] = value
            self.count += 1
        else:
            self.data[self.head] = value
            self.head = (self.head + 1) % self.capacity

    @vd.host
    def pop(self) -> Optional[i32]:
        if self.count <= 0:
            return None
        val: i32 = self.data[self.head]
        self.head = (self.head + 1) % self.capacity
        self.count -= 1
        return val

    @vd.host
    def peek(self) -> Optional[i32]:
        if self.count <= 0:
            return None
        return self.data[self.head]


@vd.host
class RingBufferF32:
    data: list[f32] = []
    head: i32 = 0
    count: i32 = 0
    capacity: i32 = 0

    @vd.host
    def init(self, capacity: i32) -> None:
        self.data.clear()
        self.head = 0
        self.count = 0
        self.capacity = capacity if capacity > 0 else 0
        for _ in range(self.capacity):
            self.data.append(f32(0.0))

    @vd.host
    def clear(self) -> None:
        self.head = 0
        self.count = 0

    @vd.host
    def size(self) -> i32:
        return self.count

    @vd.host
    def push(self, value: f32) -> None:
        if self.capacity <= 0:
            return
        if self.count < self.capacity:
            tail: i32 = (self.head + self.count) % self.capacity
            self.data[tail] = value
            self.count += 1
        else:
            self.data[self.head] = value
            self.head = (self.head + 1) % self.capacity

    @vd.host
    def pop(self) -> Optional[f32]:
        if self.count <= 0:
            return None
        val: f32 = self.data[self.head]
        self.head = (self.head + 1) % self.capacity
        self.count -= 1
        return val

    @vd.host
    def peek(self) -> Optional[f32]:
        if self.count <= 0:
            return None
        return self.data[self.head]


@vd.host
def _sift_down_i32(xs: list[i32], start: i32, end: i32) -> None:
    root: i32 = start
    while root * 2 + 1 <= end:
        child: i32 = root * 2 + 1
        swap: i32 = root
        if xs[swap] < xs[child]:
            swap = child
        if child + 1 <= end and xs[swap] < xs[child + 1]:
            swap = child + 1
        if swap == root:
            return
        tmp: i32 = xs[root]
        xs[root] = xs[swap]
        xs[swap] = tmp
        root = swap


@vd.host
def sort_i32(xs: list[i32]) -> None:
    n: i32 = len(xs)
    if n <= 1:
        return
    start: i32 = (n - 2) // 2
    while start >= 0:
        _sift_down_i32(xs, start, n - 1)
        start -= 1
    end: i32 = n - 1
    while end > 0:
        tmp: i32 = xs[end]
        xs[end] = xs[0]
        xs[0] = tmp
        end -= 1
        _sift_down_i32(xs, 0, end)


@vd.host
def _sift_down_keyed(values: list[i32], keys: list[i32], start: i32, end: i32) -> None:
    root: i32 = start
    while root * 2 + 1 <= end:
        child: i32 = root * 2 + 1
        swap: i32 = root
        if keys[swap] < keys[child]:
            swap = child
        if child + 1 <= end and keys[swap] < keys[child + 1]:
            swap = child + 1
        if swap == root:
            return
        tk: i32 = keys[root]
        keys[root] = keys[swap]
        keys[swap] = tk
        tv: i32 = values[root]
        values[root] = values[swap]
        values[swap] = tv
        root = swap


@vd.host
def sort_by_key_i32(values: list[i32], keys: list[i32]) -> None:
    n: i32 = len(values)
    if len(keys) < n:
        n = len(keys)
    if n <= 1:
        return
    start: i32 = (n - 2) // 2
    while start >= 0:
        _sift_down_keyed(values, keys, start, n - 1)
        start -= 1
    end: i32 = n - 1
    while end > 0:
        tk: i32 = keys[end]
        keys[end] = keys[0]
        keys[0] = tk
        tv: i32 = values[end]
        values[end] = values[0]
        values[0] = tv
        end -= 1
        _sift_down_keyed(values, keys, 0, end)


@vd.host
def _sift_down_str(xs: list[str], start: i32, end: i32) -> None:
    root: i32 = start
    while root * 2 + 1 <= end:
        child: i32 = root * 2 + 1
        swap: i32 = root
        if xs[swap] < xs[child]:
            swap = child
        if child + 1 <= end and xs[swap] < xs[child + 1]:
            swap = child + 1
        if swap == root:
            return
        tmp: str = xs[root]
        xs[root] = xs[swap]
        xs[swap] = tmp
        root = swap


@vd.host
def sort_str(xs: list[str]) -> None:
    n: i32 = len(xs)
    if n <= 1:
        return
    start: i32 = (n - 2) // 2
    while start >= 0:
        _sift_down_str(xs, start, n - 1)
        start -= 1
    end: i32 = n - 1
    while end > 0:
        tmp: str = xs[end]
        xs[end] = xs[0]
        xs[0] = tmp
        end -= 1
        _sift_down_str(xs, 0, end)
