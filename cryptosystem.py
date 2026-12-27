"""Image encryption and decryption pipeline for the configurable prototype."""

from dataclasses import dataclass
import hashlib
import hmac
import secrets
import struct

import numpy as np

from .chaos_maps import arnold_cat_map, inv_arnold_cat_map, pwlcm_sequence
from .config import CryptoConfig, DEFAULT_CONFIG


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
        header = _packet_header(self.version, self.nonce, self.orig_height,
                                self.orig_width, self.channels, self.side)
        return header + self.cipher_data + self.tag

    @classmethod
    def from_bytes(cls, data: bytes, cfg: CryptoConfig = DEFAULT_CONFIG) -> "CipherPacket":
        """Parse a serialized packet; semantic checks happen during decryption."""
        header_size = struct.calcsize(">B16sIIBI")
        if not isinstance(data, bytes) or len(data) < header_size + cfg.tag_bytes:
            raise ValueError("serialized packet is truncated")
        version, nonce, height, width, channels, side = struct.unpack(
            ">B16sIIBI", data[:header_size])
        cipher_data = data[header_size:-cfg.tag_bytes]
        tag = data[-cfg.tag_bytes:]
        return cls(version, nonce, height, width, channels, side, cipher_data, tag)


def _hkdf_sha256(key: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """Small HKDF-SHA256 implementation used for separated subkeys."""
    prk = hmac.new(salt, key, hashlib.sha256).digest()
    result, block, counter = bytearray(), b"", 1
    while len(result) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        result.extend(block)
        counter += 1
    return bytes(result[:length])


def _derive_keys(user_key: bytes, nonce: bytes, cfg: CryptoConfig) -> tuple[bytes, bytes]:
    """Derive independent parameter-generation and authentication keys."""
    material = _hkdf_sha256(user_key, nonce, cfg.hkdf_info, 64)
    return material[:32], material[32:]


def _derive_schedule(param_key: bytes, side: int, cfg: CryptoConfig):
    """Recreate the nonce-specific PWLCM, Cat Map, and diffusion parameters."""
    def expand(label: bytes, length: int) -> bytes:
        return hmac.new(param_key, label, hashlib.sha256).digest()[:length]

    raw = expand(b"pwlcm", 16)
    unit = int.from_bytes(raw[:8], "big") / (1 << 64)
    p = cfg.p_min + unit * (cfg.p_max - cfg.p_min)
    while any(abs(p - excluded) < 1e-12 for excluded in cfg.p_excluded):
        p = cfg.p_min + ((p - cfg.p_min + 1e-6) % (cfg.p_max - cfg.p_min))
    xunit = int.from_bytes(raw[8:], "big") / (1 << 64)
    x0 = cfg.x0_min + xunit * (cfg.x0_max - cfg.x0_min)
    if abs(x0 - 0.5) < 1e-12:
        x0 += 1e-9

    cat = expand(b"cat-map", 24)
    a = 1 + int.from_bytes(cat[:8], "big") % (side - 1) if side > 1 else 1
    b = 1 + int.from_bytes(cat[8:16], "big") % (side - 1) if side > 1 else 1
    iterations = cfg.cat_iter_min + int.from_bytes(cat[16:20], "big") % (
        cfg.cat_iter_max - cfg.cat_iter_min + 1)
    seeds = expand(b"diffusion-seeds", cfg.diffusion_seed_bytes)
    return p, x0, a, b, iterations, seeds


def _packet_header(version: int, nonce: bytes, height: int, width: int,
                   channels: int, side: int) -> bytes:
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


def encrypt_image(image: np.ndarray, user_key: bytes, *, nonce: bytes | None = None,
                  cfg: CryptoConfig = DEFAULT_CONFIG) -> CipherPacket:
    """Encrypt an HxW grayscale/RGB array using the configurable pipeline."""
    if not isinstance(user_key, bytes) or not user_key:
        raise ValueError("user_key must be nonempty bytes")
    nonce = secrets.token_bytes(cfg.nonce_bytes) if nonce is None else nonce
    if len(nonce) != cfg.nonce_bytes:
        raise ValueError("nonce has incorrect length")
    padded, height, width, channels = _normalize_image(image)
    side = padded.shape[0]

    param_key, tag_key = _derive_keys(user_key, nonce, cfg)
    p, x0, a, b, iterations, seeds = _derive_schedule(param_key, side, cfg)

    permuted = np.empty_like(padded)
    for channel in range(channels):
        permuted[:, :, channel:channel + 1] = arnold_cat_map(
            padded[:, :, channel:channel + 1], a, b,
            iterations + channel * cfg.rgb_channel_offset)

    flat = permuted.reshape(-1)
    stream = pwlcm_sequence(x0, p, flat.size, cfg)
    forward = np.empty_like(flat)
    previous = seeds[0]
    for i in range(flat.size):
        forward[i] = flat[i] ^ stream[i] ^ previous
        previous = int(forward[i])
    cipher = np.empty_like(flat)
    following = seeds[-1]
    for i in range(flat.size - 1, -1, -1):
        cipher[i] = forward[i] ^ stream[flat.size - 1 - i] ^ following
        following = int(cipher[i])

    header = _packet_header(cfg.packet_version, nonce, height, width, channels, side)
    payload = cipher.tobytes()
    tag = hmac.new(tag_key, header + payload, hashlib.sha256).digest()[:cfg.tag_bytes]
    return CipherPacket(cfg.packet_version, nonce, height, width, channels,
                        side, payload, tag)


def decrypt_image(packet: CipherPacket | bytes, user_key: bytes,
                  cfg: CryptoConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Authenticate and decrypt a packet produced by :func:`encrypt_image`."""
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

    param_key, tag_key = _derive_keys(user_key, packet.nonce, cfg)
    header = _packet_header(packet.version, packet.nonce, packet.orig_height,
                            packet.orig_width, packet.channels, packet.side)
    expected_tag = hmac.new(tag_key, header + packet.cipher_data,
                            hashlib.sha256).digest()[:cfg.tag_bytes]
    if not hmac.compare_digest(packet.tag, expected_tag):
        raise ValueError("packet authentication failed (wrong key or altered data)")

    p, x0, a, b, iterations, seeds = _derive_schedule(param_key, packet.side, cfg)
    length = packet.side * packet.side * packet.channels
    cipher = np.frombuffer(packet.cipher_data, dtype=np.uint8)
    stream = pwlcm_sequence(x0, p, length, cfg)

    # Reverse the second (descending-index) diffusion pass.
    forward = np.empty_like(cipher)
    following = seeds[-1]
    for i in range(length - 1, -1, -1):
        forward[i] = cipher[i] ^ stream[length - 1 - i] ^ following
        following = int(cipher[i])

    # Reverse the first (ascending-index) diffusion pass.
    permuted_flat = np.empty_like(forward)
    previous = seeds[0]
    for i in range(length):
        permuted_flat[i] = forward[i] ^ stream[i] ^ previous
        previous = int(forward[i])
    permuted = permuted_flat.reshape(packet.side, packet.side, packet.channels)

    padded = np.empty_like(permuted)
    for channel in range(packet.channels):
        padded[:, :, channel:channel + 1] = inv_arnold_cat_map(
            permuted[:, :, channel:channel + 1], a, b,
            iterations + channel * cfg.rgb_channel_offset)
    image = padded[:packet.orig_height, :packet.orig_width]
    return image[:, :, 0] if packet.channels == 1 else image
