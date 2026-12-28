"""Hamming(7,4) Forward Error Correction (FEC) for noisy tactical RF links."""

from __future__ import annotations

# Standard systematic Hamming(7,4) generator & parity-check tables over 4-bit nibbles.
# Stores each 4-bit nibble as a 7-bit codeword in the lower 7 bits of a byte.
# Corrects any 1-bit error per 7-bit codeword.

_G_ROWS = (0b1000111, 0b0100110, 0b0010101, 0b0001011)
# H columns for bit positions 6..0 (d3, d2, d1, d0, p2, p1, p0):
_SYNDROME_TO_BIT = {
    0b111: 6,
    0b110: 5,
    0b101: 4,
    0b011: 3,
    0b100: 2,
    0b010: 1,
    0b001: 0,
}


def _encode_nibble(nibble: int) -> int:
    code = 0
    for i in range(4):
        if (nibble >> (3 - i)) & 1:
            code ^= _G_ROWS[i]
    return code


def _decode_nibble(code7: int) -> tuple[int, bool]:
    """Decode a 7-bit Hamming codeword; returns (4-bit nibble, corrected_flag)."""
    c = code7 & 0x7F
    d3 = (c >> 6) & 1
    d2 = (c >> 5) & 1
    d1 = (c >> 4) & 1
    d0 = (c >> 3) & 1
    p2 = (c >> 2) & 1
    p1 = (c >> 1) & 1
    p0 = c & 1

    s2 = p2 ^ d3 ^ d2 ^ d1
    s1 = p1 ^ d3 ^ d2 ^ d0
    s0 = p0 ^ d3 ^ d1 ^ d0
    syndrome = (s2 << 2) | (s1 << 1) | s0

    corrected = False
    if syndrome != 0:
        bit_pos = _SYNDROME_TO_BIT.get(syndrome)
        if bit_pos is not None:
            c ^= 1 << bit_pos
            corrected = True

    return (c >> 3) & 0x0F, corrected


def fec_encode(data: bytes) -> bytes:
    """Encode each byte into two Hamming(7,4) codeword bytes (2x expansion)."""
    out = bytearray(len(data) * 2)
    for i, b in enumerate(data):
        out[2 * i] = _encode_nibble((b >> 4) & 0x0F)
        out[2 * i + 1] = _encode_nibble(b & 0x0F)
    return bytes(out)


def fec_decode(encoded: bytes) -> tuple[bytes, int]:
    """Decode Hamming(7,4) codeword bytes back to original bytes + count of corrected bit errors."""
    if len(encoded) % 2 != 0:
        raise ValueError("FEC-encoded buffer length must be even")
    out = bytearray(len(encoded) // 2)
    corrected_count = 0
    for i in range(len(out)):
        hi, c1 = _decode_nibble(encoded[2 * i])
        lo, c2 = _decode_nibble(encoded[2 * i + 1])
        out[i] = (hi << 4) | lo
        corrected_count += int(c1) + int(c2)
    return bytes(out), corrected_count
