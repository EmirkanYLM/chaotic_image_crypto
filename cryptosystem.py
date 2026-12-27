"""Image encryption and decryption pipeline (Arnold Cat Map + circular-wrapped 3-pass PWLCM)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import secrets
import struct

import numpy as np

from .chaos_maps import (
    arnold_cat_map,
    cat_map_fixed_point_count,
    cat_map_is_identity,
    cat_map_matrix_power,
    inv_arnold_cat_map,
    pwlcm_byte_pair,
)
from .config import CryptoConfig, DEFAULT_CONFIG

_ROTL_TABLES: dict[int, bytes] = {
    shift: bytes(((x << shift) | (x >> (8 - shift))) & 0xFF for x in range(256))
    for shift in range(1, 8)
}


@dataclass(frozen=True)
class CipherPacket:
    version: int
    nonce: bytes
    orig_height: int
    orig_width: int
    channels: int
    side: int
    cipher_data: bytes
    tag: bytes

    def to_bytes(self) -> bytes:
        """Serialize the fixed header followed by ciphertext and authentication tag."""
        header = _packet_header(
            self.version, self.nonce, self.orig_height,
            self.orig_width, self.channels, self.side,
        )
        return header + self.cipher_data + self.tag

    @classmethod
    def from_bytes(cls, data: bytes, cfg: CryptoConfig = DEFAULT_CONFIG) -> "CipherPacket":
        """Parse a serialized packet; semantic checks happen during decryption."""
        header_size = struct.calcsize(">B16sIIBI")
        if not isinstance(data, bytes) or len(data) < header_size + cfg.tag_bytes:
            raise ValueError("serialized packet is truncated")
        version, nonce, height, width, channels, side = struct.unpack(
            ">B16sIIBI", data[:header_size],
        )
        cipher_data = data[header_size:-cfg.tag_bytes]
        tag = data[-cfg.tag_bytes:]
        return cls(version, nonce, height, width, channels, side, cipher_data, tag)


@dataclass(frozen=True)
class KeySchedule:
    """Nonce-bound key schedule for v3.1 (three independent PWLCM streams + validated Cat Map)."""

    x0: float
    p: float
    x0_2: float
    p_2: float
    x0_3: float
    p_3: float
    a: int
    b: int
    k_iter: int
    ch_step: int
    c0_p1: int
    c0_p2: int
    c0_p3: int
    param_key: bytes
    tag_key: bytes


def _hkdf_sha256(key: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """HKDF-SHA256 key derivation (RFC 5869)."""
    prk = hmac.new(salt, key, hashlib.sha256).digest()
    result, block, counter = bytearray(), b"", 1
    while len(result) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        result.extend(block)
        counter += 1
    return bytes(result[:length])


def _derive_master_material(user_key: bytes, nonce: bytes, cfg: CryptoConfig) -> tuple[bytes, bytes]:
    """Derive 64 bytes of independent parameter and authentication key material."""
    ikm = user_key
    if cfg.kdf_mode == "argon2id":
        try:
            from argon2.low_level import Type, hash_secret_raw  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "kdf_mode='argon2id' requires the optional 'argon2-cffi' package"
            ) from exc
        ikm = hash_secret_raw(
            secret=user_key,
            salt=nonce,
            time_cost=2,
            memory_cost=65536,
            parallelism=1,
            hash_len=32,
            type=Type.ID,
        )
    material = _hkdf_sha256(ikm, nonce, cfg.hkdf_info, 64)
    return material[:32], material[32:]


def _resolve_ch_step(raw_val: int, cfg: CryptoConfig) -> int:
    if cfg.rgb_channel_offset is True:
        span = cfg.ch_step_max - cfg.ch_step_min + 1
        return cfg.ch_step_min + (raw_val % span)
    if cfg.rgb_channel_offset is False or cfg.rgb_channel_offset == 0:
        return 0
    return int(cfg.rgb_channel_offset)


def _cat_params_valid(
    a: int, b: int, k_iter: int, ch_step: int,
    side: int, channels: int, cfg: CryptoConfig,
) -> bool:
    if side < 2:
        return True
    min_possible_ratio = 1.0 / float(side * side)
    ratio_limit = max(cfg.max_fixed_point_ratio, min_possible_ratio)
    for c_idx in range(channels):
        k_c = k_iter + c_idx * ch_step
        matrix = cat_map_matrix_power(a, b, k_c, side)
        if cat_map_is_identity(matrix, side):
            return False
        ratio = cat_map_fixed_point_count(matrix, side) / float(side * side)
        if ratio > ratio_limit + 1e-15:
            return False
    return True


def _map_pwlcm_pair(raw16: bytes, cfg: CryptoConfig) -> tuple[float, float]:
    unit_p = int.from_bytes(raw16[:8], "big") / float(1 << 64)
    p = cfg.p_min + unit_p * (cfg.p_max - cfg.p_min)
    while any(abs(p - excluded) < 1e-12 for excluded in cfg.p_excluded):
        p = cfg.p_min + ((p - cfg.p_min + 1e-6) % (cfg.p_max - cfg.p_min))

    unit_x0 = int.from_bytes(raw16[8:16], "big") / float(1 << 64)
    x0 = cfg.x0_min + unit_x0 * (cfg.x0_max - cfg.x0_min)
    if abs(x0 - 0.5) < 1e-12:
        x0 = min(cfg.x0_max - 1e-9, x0 + 1e-9)
    return x0, p


def derive_keys(
    user_key: bytes,
    nonce: bytes,
    side: int,
    channels: int = 1,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> KeySchedule:
    """Derive 3 independent PWLCM pairs, validated Cat Map, IVs, and HMAC keys."""
    if not isinstance(user_key, bytes) or not user_key:
        raise ValueError("user_key must be nonempty bytes")
    if not isinstance(nonce, bytes) or len(nonce) != cfg.nonce_bytes:
        raise ValueError("nonce has incorrect length")
    if side < 1 or channels not in (1, 3):
        raise ValueError("invalid side or channel count")

    param_key, tag_key = _derive_master_material(user_key, nonce, cfg)

    def expand(label: bytes, length: int) -> bytes:
        return hmac.new(param_key, label, hashlib.sha256).digest()[:length]

    x0_1, p_1 = _map_pwlcm_pair(expand(b"pwlcm-pass-1", 16), cfg)
    x0_2, p_2 = _map_pwlcm_pair(expand(b"pwlcm-pass-2", 16), cfg)
    x0_3, p_3 = _map_pwlcm_pair(expand(b"pwlcm-pass-3", 16), cfg)

    k_span = cfg.cat_iter_max - cfg.cat_iter_min + 1
    a = b = 1
    k_iter = cfg.cat_iter_min
    ch_step = 0
    for attempt in range(256):
        label = b"cat-map" if attempt == 0 else b"cat-map:" + attempt.to_bytes(4, "big")
        cat = expand(label, 24)
        a = 1 + int.from_bytes(cat[:8], "big") % (side - 1) if side > 1 else 1
        b = 1 + int.from_bytes(cat[8:16], "big") % (side - 1) if side > 1 else 1
        k_iter = cfg.cat_iter_min + int.from_bytes(cat[16:20], "big") % k_span
        ch_step = _resolve_ch_step(int.from_bytes(cat[20:24], "big"), cfg)
        if _cat_params_valid(a, b, k_iter, ch_step, side, channels, cfg):
            break

    seeds = expand(b"diffusion-seeds", cfg.diffusion_seed_bytes)
    return KeySchedule(
        x0=x0_1,
        p=p_1,
        x0_2=x0_2,
        p_2=p_2,
        x0_3=x0_3,
        p_3=p_3,
        a=a,
        b=b,
        k_iter=k_iter,
        ch_step=ch_step,
        c0_p1=int(seeds[0]),
        c0_p2=int(seeds[1]),
        c0_p3=int(seeds[2]),
        param_key=param_key,
        tag_key=tag_key,
    )


def _packet_header(
    version: int, nonce: bytes, height: int, width: int, channels: int, side: int
) -> bytes:
    return struct.pack(">B16sIIBI", version, nonce, height, width, channels, side)


def _normalize_image(image: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError("image must be uint8")
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3):
        raise ValueError("expected grayscale or RGB image")
    height, width, channels = arr.shape
    if min(height, width) < 1:
        raise ValueError("image dimensions must be positive")
    side = max(height, width)
    padded = np.zeros((side, side, channels), dtype=np.uint8)
    padded[:height, :width] = arr
    return padded, height, width, channels


def _fwd_diffuse_pass(
    src: bytes | bytearray,
    za: bytes,
    zb: bytes,
    c0: int,
    shift: int,
    *,
    start: int = 0,
    base_out: bytearray | bytes | None = None,
) -> bytearray:
    """Pass i -> i+1: out[i] = ((src[i] + rotl(out[i-1], shift) + za[i]) mod 256) ^ zb[i]."""
    n = len(src)
    if base_out is not None and start > 0:
        out = bytearray(base_out)
        prev = out[start - 1]
    else:
        out = bytearray(n)
        prev = c0
        start = 0
    rot = _ROTL_TABLES[shift]
    for i in range(start, n):
        prev = ((src[i] + rot[prev] + za[i]) & 0xFF) ^ zb[i]
        out[i] = prev
    return out


def _bwd_diffuse_pass(
    src: bytes | bytearray,
    za: bytes,
    zb: bytes,
    c0: int,
    shift: int,
) -> bytearray:
    """Pass i -> i-1: out[i] = ((src[i] + rotl(out[i+1], shift) + za[i]) mod 256) ^ zb[i]."""
    n = len(src)
    out = bytearray(n)
    nxt = c0
    rot = _ROTL_TABLES[shift]
    for i in range(n - 1, -1, -1):
        nxt = ((src[i] + rot[nxt] + za[i]) & 0xFF) ^ zb[i]
        out[i] = nxt
    return out


def _inv_fwd_diffuse_pass(
    dst: np.ndarray,
    za_bytes: bytes,
    zb_bytes: bytes,
    c0: int,
    shift: int,
) -> np.ndarray:
    """Vectorized exact inverse of :func:`_fwd_diffuse_pass`."""
    za = np.frombuffer(za_bytes, dtype=np.uint8)
    zb = np.frombuffer(zb_bytes, dtype=np.uint8)
    prev = np.empty_like(dst)
    prev[0] = np.uint8(c0)
    if dst.size > 1:
        prev[1:] = dst[:-1]
    p16 = prev.astype(np.uint16)
    rot_p = (((p16 << shift) | (p16 >> (8 - shift))) & 0xFF).astype(np.int16)
    return (((dst ^ zb).astype(np.int16) - rot_p - za.astype(np.int16)) & 0xFF).astype(np.uint8)


def _inv_bwd_diffuse_pass(
    dst: np.ndarray,
    za_bytes: bytes,
    zb_bytes: bytes,
    c0: int,
    shift: int,
) -> np.ndarray:
    """Vectorized exact inverse of :func:`_bwd_diffuse_pass`."""
    za = np.frombuffer(za_bytes, dtype=np.uint8)
    zb = np.frombuffer(zb_bytes, dtype=np.uint8)
    nxt = np.empty_like(dst)
    if dst.size > 1:
        nxt[:-1] = dst[1:]
    nxt[-1] = np.uint8(c0)
    n16 = nxt.astype(np.uint16)
    rot_n = (((n16 << shift) | (n16 >> (8 - shift))) & 0xFF).astype(np.int16)
    return (((dst ^ zb).astype(np.int16) - rot_n - za.astype(np.int16)) & 0xFF).astype(np.uint8)


def _generate_pass_streams(
    schedule: KeySchedule,
    length: int,
    cfg: CryptoConfig,
) -> tuple[tuple[bytes, bytes], tuple[bytes, bytes], tuple[bytes, bytes]]:
    s1 = pwlcm_byte_pair(schedule.x0, schedule.p, length, cfg)
    s2 = pwlcm_byte_pair(schedule.x0_2, schedule.p_2, length, cfg)
    s3 = pwlcm_byte_pair(schedule.x0_3, schedule.p_3, length, cfg)
    return s1, s2, s3


def _diffuse_passes(
    flat_bytes: bytes | bytearray,
    streams: tuple[tuple[bytes, bytes], tuple[bytes, bytes], tuple[bytes, bytes]],
    schedule: KeySchedule,
    cfg: CryptoConfig,
) -> bytes:
    """Three-pass circular-wrapped nonlinear bit-rotated diffusion: Fwd -> wrap -> Fwd -> Bwd.

    Pass 1 (Fwd) guarantees that T1[L-1] changes for any single-byte perturbation at any
    index k in [0, L-1]. Folding rotl(T1[L-1]) into T1[0] guarantees propagation from
    index 0 across [0, k-1] during Pass 2 (Fwd), eliminating tail-boundary collapse.
    Pass 3 (Bwd) completes uniform bidirectional mixing with 4-byte localized inverse error.
    """
    (z1a, z1b), (z2a, z2b), (z3a, z3b) = streams
    r1, r2, r3 = cfg.diffusion_rotations
    t1 = _fwd_diffuse_pass(flat_bytes, z1a, z1b, schedule.c0_p1, r1)
    if len(t1) > 1:
        wrap_rot = _ROTL_TABLES[cfg.diffusion_wrap_rotation]
        t1[0] = (t1[0] + wrap_rot[t1[-1]]) & 0xFF
    t2 = _fwd_diffuse_pass(t1, z2a, z2b, schedule.c0_p2, r2)
    c = _bwd_diffuse_pass(t2, z3a, z3b, schedule.c0_p3, r3)
    return bytes(c)


def _inv_diffuse_passes(
    cipher: np.ndarray,
    streams: tuple[tuple[bytes, bytes], tuple[bytes, bytes], tuple[bytes, bytes]],
    schedule: KeySchedule,
    cfg: CryptoConfig,
) -> np.ndarray:
    """Vectorized exact inverse of :func:`_diffuse_passes`."""
    (z1a, z1b), (z2a, z2b), (z3a, z3b) = streams
    r1, r2, r3 = cfg.diffusion_rotations
    t2 = _inv_bwd_diffuse_pass(cipher, z3a, z3b, schedule.c0_p3, r3)
    t1 = _inv_fwd_diffuse_pass(t2, z2a, z2b, schedule.c0_p2, r2)
    if t1.size > 1:
        wrap_rot = _ROTL_TABLES[cfg.diffusion_wrap_rotation]
        t1 = t1.copy()
        t1[0] = np.uint8((int(t1[0]) - wrap_rot[int(t1[-1])]) & 0xFF)
    return _inv_fwd_diffuse_pass(t1, z1a, z1b, schedule.c0_p1, r1)


def encrypt_image(
    image: np.ndarray,
    user_key: bytes,
    *,
    nonce: bytes | None = None,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> CipherPacket:
    """Encrypt an HxW grayscale or HxWx3 RGB uint8 image into a v3.1 CipherPacket."""
    if not isinstance(user_key, bytes) or not user_key:
        raise ValueError("user_key must be nonempty bytes")
    nonce = secrets.token_bytes(cfg.nonce_bytes) if nonce is None else nonce
    if len(nonce) != cfg.nonce_bytes:
        raise ValueError("nonce has incorrect length")
    padded, height, width, channels = _normalize_image(image)
    side = padded.shape[0]

    schedule = derive_keys(user_key, nonce, side, channels, cfg)

    permuted = np.empty_like(padded)
    for channel in range(channels):
        permuted[:, :, channel:channel + 1] = arnold_cat_map(
            padded[:, :, channel:channel + 1],
            schedule.a,
            schedule.b,
            schedule.k_iter + channel * schedule.ch_step,
        )

    flat_bytes = np.ascontiguousarray(permuted).tobytes()
    streams = _generate_pass_streams(schedule, len(flat_bytes), cfg)
    payload = _diffuse_passes(flat_bytes, streams, schedule, cfg)

    header = _packet_header(cfg.packet_version, nonce, height, width, channels, side)
    tag = hmac.new(schedule.tag_key, header + payload, hashlib.sha256).digest()[:cfg.tag_bytes]
    return CipherPacket(
        cfg.packet_version, nonce, height, width, channels, side, payload, tag,
    )


def decrypt_packet_unauthenticated(
    packet: CipherPacket,
    schedule: KeySchedule,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Decrypt a packet with an explicit schedule WITHOUT HMAC verification.

    Intended strictly for offline security evaluation (noise/crop robustness and
    parameter-perturbation sensitivity). Production callers must use :func:`decrypt_image`.
    """
    length = packet.side * packet.side * packet.channels
    if len(packet.cipher_data) != length:
        raise ValueError("ciphertext length does not match packet dimensions")
    cipher = np.frombuffer(packet.cipher_data, dtype=np.uint8)
    streams = _generate_pass_streams(schedule, length, cfg)
    permuted_flat = _inv_diffuse_passes(cipher, streams, schedule, cfg)
    permuted = permuted_flat.reshape(packet.side, packet.side, packet.channels)

    padded = np.empty_like(permuted)
    for channel in range(packet.channels):
        padded[:, :, channel:channel + 1] = inv_arnold_cat_map(
            permuted[:, :, channel:channel + 1],
            schedule.a,
            schedule.b,
            schedule.k_iter + channel * schedule.ch_step,
        )
    image = padded[:packet.orig_height, :packet.orig_width]
    return image[:, :, 0].copy() if packet.channels == 1 else image.copy()


def decrypt_image(
    packet: CipherPacket | bytes,
    user_key: bytes,
    cfg: CryptoConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Authenticate (HMAC-SHA256) and decrypt a packet produced by :func:`encrypt_image`."""
    if isinstance(packet, bytes):
        packet = CipherPacket.from_bytes(packet, cfg)
    if not isinstance(packet, CipherPacket):
        raise TypeError("packet must be CipherPacket or its serialized bytes")
    if not isinstance(user_key, bytes) or not user_key:
        raise ValueError("user_key must be nonempty bytes")
    if packet.version != cfg.packet_version:
        raise ValueError("unsupported packet version")
    if len(packet.nonce) != cfg.nonce_bytes:
        raise ValueError("packet nonce has incorrect length")
    if packet.channels not in (1, 3):
        raise ValueError("packet must contain one or three channels")
    if packet.orig_height < 1 or packet.orig_width < 1:
        raise ValueError("packet dimensions must be positive")
    if packet.side != max(packet.orig_height, packet.orig_width):
        raise ValueError("packet square size does not match original dimensions")
    if len(packet.cipher_data) != packet.side * packet.side * packet.channels:
        raise ValueError("ciphertext length does not match packet dimensions")
    if len(packet.tag) != cfg.tag_bytes:
        raise ValueError("packet authentication tag has incorrect length")

    schedule = derive_keys(user_key, packet.nonce, packet.side, packet.channels, cfg)
    header = _packet_header(
        packet.version, packet.nonce, packet.orig_height,
        packet.orig_width, packet.channels, packet.side,
    )
    expected_tag = hmac.new(
        schedule.tag_key, header + packet.cipher_data, hashlib.sha256,
    ).digest()[:cfg.tag_bytes]
    if not hmac.compare_digest(packet.tag, expected_tag):
        raise ValueError("packet authentication failed (wrong key or altered data)")

    return decrypt_packet_unauthenticated(packet, schedule, cfg)
