"""HostLang zero-dependency JSON codec & typed field readers with full Python + AOT parity."""

from __future__ import annotations

from typing import Optional

import vernon_dsl as vd
from vernon_dsl import HostError, f32, i32


@vd.host
def _digit_value(ch: str) -> i32:
    if ch == "0":
        return 0
    if ch == "1":
        return 1
    if ch == "2":
        return 2
    if ch == "3":
        return 3
    if ch == "4":
        return 4
    if ch == "5":
        return 5
    if ch == "6":
        return 6
    if ch == "7":
        return 7
    if ch == "8":
        return 8
    if ch == "9":
        return 9
    return -1


@vd.host
def parse_i32(text: str) -> Optional[i32]:
    s: str = text.strip()
    n: i32 = len(s)
    if n == 0:
        return None
    neg: bool = False
    i: i32 = 0
    if s[0] == "-":
        neg = True
        i = 1
    elif s[0] == "+":
        i = 1
    if i >= n:
        return None
    acc: i32 = 0
    while i < n:
        d: i32 = _digit_value(s[i])
        if d < 0:
            return None
        acc = acc * 10 + d
        i += 1
    return -acc if neg else acc


@vd.host
def parse_f32(text: str) -> Optional[f32]:
    s: str = text.strip()
    n: i32 = len(s)
    if n == 0:
        return None
    neg: bool = False
    i: i32 = 0
    if s[0] == "-":
        neg = True
        i = 1
    elif s[0] == "+":
        i = 1
    if i >= n:
        return None
    acc: f32 = f32(0.0)
    has_digit: bool = False
    while i < n and s[i] != ".":
        d: i32 = _digit_value(s[i])
        if d < 0:
            return None
        acc = acc * f32(10.0) + f32(d)
        has_digit = True
        i += 1
    if i < n and s[i] == ".":
        i += 1
        place: f32 = f32(0.1)
        while i < n:
            d2: i32 = _digit_value(s[i])
            if d2 < 0:
                return None
            acc = acc + f32(d2) * place
            place = place * f32(0.1)
            has_digit = True
            i += 1
    if not has_digit:
        return None
    return -acc if neg else acc


@vd.host
def json_encode_str(s: str) -> str:
    escaped: str = (
        s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )
    return '"' + escaped + '"'


@vd.host
def json_decode_str_token(token: str) -> Optional[str]:
    s: str = token.strip()
    n: i32 = len(s)
    if n < 2 or s[0] != '"' or s[n - 1] != '"':
        return None
    out: str = ""
    i: i32 = 1
    end: i32 = n - 1
    while i < end:
        ch: str = s[i]
        if ch == "\\":
            if i + 1 >= end:
                return None
            nxt: str = s[i + 1]
            if nxt == '"':
                out += '"'
            elif nxt == "\\":
                out += "\\"
            elif nxt == "n":
                out += "\n"
            elif nxt == "r":
                out += "\r"
            elif nxt == "t":
                out += "\t"
            elif nxt == "/":
                out += "/"
            else:
                out += nxt
            i += 2
        else:
            out += ch
            i += 1
    return out


@vd.host
def json_encode_i32_list(xs: list[i32]) -> str:
    out: str = "["
    for idx, v in enumerate(xs):
        if idx > 0:
            out += ","
        out += f"{v}"
    out += "]"
    return out


@vd.host
def json_encode_i32_dict(d: dict[str, i32]) -> str:
    out: str = "{"
    first: bool = True
    for k, v in d.items():
        if not first:
            out += ","
        first = False
        out += json_encode_str(k) + ":" + f"{v}"
    out += "}"
    return out


@vd.host
def json_encode_str_dict(d: dict[str, str]) -> str:
    out: str = "{"
    first: bool = True
    for k, v in d.items():
        if not first:
            out += ","
        first = False
        out += json_encode_str(k) + ":" + json_encode_str(v)
    out += "}"
    return out


@vd.host
def _split_top_level(body: str) -> list[str]:
    parts: list[str] = []
    n: i32 = len(body)
    start: i32 = 0
    depth: i32 = 0
    in_str: bool = False
    i: i32 = 0
    while i < n:
        ch: str = body[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{" or ch == "[":
                depth += 1
            elif ch == "}" or ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(body[start:i])
                start = i + 1
        i += 1
    if start < n:
        parts.append(body[start:n])
    return parts


@vd.host
def _find_top_level_colon(entry: str) -> i32:
    n: i32 = len(entry)
    in_str: bool = False
    i: i32 = 0
    while i < n:
        ch: str = entry[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == ":":
                return i
        i += 1
    return -1


@vd.host
def json_decode_i32_list(text: str) -> list[i32]:
    s: str = text.strip()
    n: i32 = len(s)
    if n < 2 or s[0] != "[" or s[n - 1] != "]":
        raise HostError(-8)
    inner: str = s[1 : n - 1].strip()
    out: list[i32] = []
    if len(inner) == 0:
        return out
    for part in _split_top_level(inner):
        val: Optional[i32] = parse_i32(part)
        if val is None:
            raise HostError(-8)
        out.append(val)
    return out


@vd.host
def json_decode_i32_dict(text: str) -> dict[str, i32]:
    s: str = text.strip()
    n: i32 = len(s)
    if n < 2 or s[0] != "{" or s[n - 1] != "}":
        raise HostError(-8)
    inner: str = s[1 : n - 1].strip()
    out: dict[str, i32] = {}
    if len(inner) == 0:
        return out
    for entry in _split_top_level(inner):
        colon: i32 = _find_top_level_colon(entry)
        if colon < 0:
            raise HostError(-8)
        k: Optional[str] = json_decode_str_token(entry[0:colon])
        v: Optional[i32] = parse_i32(entry[colon + 1 : len(entry)])
        if k is None or v is None:
            raise HostError(-8)
        out[k] = v
    return out


@vd.host
def json_decode_str_dict(text: str) -> dict[str, str]:
    s: str = text.strip()
    n: i32 = len(s)
    if n < 2 or s[0] != "{" or s[n - 1] != "}":
        raise HostError(-8)
    inner: str = s[1 : n - 1].strip()
    out: dict[str, str] = {}
    if len(inner) == 0:
        return out
    for entry in _split_top_level(inner):
        colon: i32 = _find_top_level_colon(entry)
        if colon < 0:
            raise HostError(-8)
        k: Optional[str] = json_decode_str_token(entry[0:colon])
        v: Optional[str] = json_decode_str_token(entry[colon + 1 : len(entry)])
        if k is None or v is None:
            raise HostError(-8)
        out[k] = v
    return out


@vd.host
def _json_find_raw(text: str, key: str) -> Optional[str]:
    s: str = text.strip()
    n: i32 = len(s)
    if n < 2 or s[0] != "{" or s[n - 1] != "}":
        return None
    inner: str = s[1 : n - 1].strip()
    if len(inner) == 0:
        return None
    for entry in _split_top_level(inner):
        colon: i32 = _find_top_level_colon(entry)
        if colon < 0:
            continue
        k: Optional[str] = json_decode_str_token(entry[0:colon])
        if k is not None and k == key:
            return entry[colon + 1 : len(entry)].strip()
    return None


@vd.host
def json_get_i32(text: str, key: str) -> Optional[i32]:
    raw: Optional[str] = _json_find_raw(text, key)
    if raw is None:
        return None
    return parse_i32(raw)


@vd.host
def json_get_f32(text: str, key: str) -> Optional[f32]:
    raw: Optional[str] = _json_find_raw(text, key)
    if raw is None:
        return None
    return parse_f32(raw)


@vd.host
def json_get_str(text: str, key: str) -> Optional[str]:
    raw: Optional[str] = _json_find_raw(text, key)
    if raw is None:
        return None
    return json_decode_str_token(raw)


@vd.host
def json_get_bool(text: str, key: str) -> Optional[bool]:
    raw: Optional[str] = _json_find_raw(text, key)
    if raw is None:
        return None
    if raw == "true":
        return True
    if raw == "false":
        return False
    return None
