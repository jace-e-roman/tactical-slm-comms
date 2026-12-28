"""Compact tactical binary wire codec with CRC-16 integrity checking."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, asdict
from enum import IntEnum


class MsgType(IntEnum):
    SITREP = 0
    SALUTE = 1
    ISR_CONTACT = 2
    MEDEVAC = 3
    LOGISTICS = 4
    EW_ALERT = 5
    COMMAND = 6

    @classmethod
    def from_str(cls, val: str) -> "MsgType":
        norm = val.strip().upper().replace("-", "_").replace(" ", "_")
        aliases = {
            "SITREP": cls.SITREP,
            "SALUTE": cls.SALUTE,
            "ISR": cls.ISR_CONTACT,
            "ISR_CONTACT": cls.ISR_CONTACT,
            "CONTACT": cls.ISR_CONTACT,
            "MEDEVAC": cls.MEDEVAC,
            "CASEVAC": cls.MEDEVAC,
            "LOGISTICS": cls.LOGISTICS,
            "RESUPPLY": cls.LOGISTICS,
            "EW": cls.EW_ALERT,
            "EW_ALERT": cls.EW_ALERT,
            "JAMMING": cls.EW_ALERT,
            "COMMAND": cls.COMMAND,
            "TASKING": cls.COMMAND,
        }
        return aliases.get(norm, cls.SITREP)


class Priority(IntEnum):
    ROUTINE = 0
    PRIORITY = 1
    IMMEDIATE = 2
    FLASH = 3

    @classmethod
    def from_str(cls, val: str) -> "Priority":
        norm = val.strip().upper()
        aliases = {
            "ROUTINE": cls.ROUTINE,
            "LOW": cls.ROUTINE,
            "PRIORITY": cls.PRIORITY,
            "MEDIUM": cls.PRIORITY,
            "IMMEDIATE": cls.IMMEDIATE,
            "HIGH": cls.IMMEDIATE,
            "FLASH": cls.FLASH,
            "CRITICAL": cls.FLASH,
        }
        return aliases.get(norm, cls.ROUTINE)


@dataclass
class TacticalFrame:
    """Compact structured representation of a tactical communication."""

    msg_type: MsgType
    priority: Priority
    unit_id: str
    grid: str
    threat_level: int  # 0 (none) to 3 (critical)
    entity_count: int
    summary_code: str
    timestamp_offset_s: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["msg_type"] = self.msg_type.name
        d["priority"] = self.priority.name
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TacticalFrame":
        return cls(
            msg_type=MsgType.from_str(str(data.get("msg_type", "SITREP"))),
            priority=Priority.from_str(str(data.get("priority", "ROUTINE"))),
            unit_id=str(data.get("unit_id", "UNK"))[:32],
            grid=str(data.get("grid", "UNK"))[:32],
            threat_level=max(0, min(3, int(data.get("threat_level", 0) or 0))),
            entity_count=max(0, min(65535, int(data.get("entity_count", 0) or 0))),
            summary_code=str(data.get("summary_code", ""))[:120],
            timestamp_offset_s=max(0, min(65535, int(data.get("timestamp_offset_s", 0) or 0))),
        )


def crc16_ccitt(data: bytes) -> int:
    """Compute CRC-16-CCITT (0x1021, init 0xFFFF) over data."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _pack_short_str(text: str, max_len: int = 32) -> bytes:
    raw = text.encode("utf-8")[:max_len]
    return bytes([len(raw)]) + raw


def _pack_summary(text: str) -> bytes:
    raw = text.encode("utf-8")[:127]
    comp = zlib.compress(raw, level=9)
    if len(comp) < len(raw) and len(comp) <= 127:
        return bytes([0x80 | len(comp)]) + comp
    return bytes([len(raw)]) + raw


def encode_frame(frame: TacticalFrame) -> bytes:
    """Encode a TacticalFrame into a compact binary packet with CRC-16 trailer."""
    version = 1
    b0 = ((version & 0x03) << 6) | ((int(frame.msg_type) & 0x0F) << 2) | (int(frame.priority) & 0x03)
    b1 = (frame.threat_level & 0x03) << 6
    header = struct.pack(">BBHH", b0, b1, frame.timestamp_offset_s & 0xFFFF, frame.entity_count & 0xFFFF)
    body = (
        header
        + _pack_short_str(frame.unit_id, 32)
        + _pack_short_str(frame.grid, 32)
        + _pack_summary(frame.summary_code)
    )
    crc = crc16_ccitt(body)
    return body + struct.pack(">H", crc)


def decode_frame(packet: bytes) -> TacticalFrame:
    """Decode and CRC-verify a binary tactical packet into a TacticalFrame."""
    if len(packet) < 11:
        raise ValueError(f"Packet too short: {len(packet)} bytes")

    body, crc_bytes = packet[:-2], packet[-2:]
    expected_crc = struct.unpack(">H", crc_bytes)[0]
    actual_crc = crc16_ccitt(body)
    if actual_crc != expected_crc:
        raise ValueError(f"CRC mismatch: expected 0x{expected_crc:04x}, got 0x{actual_crc:04x}")

    b0, b1, ts_offset, entity_count = struct.unpack(">BBHH", body[:6])
    version = (b0 >> 6) & 0x03
    if version != 1:
        raise ValueError(f"Unsupported wire version: {version}")

    msg_type = MsgType((b0 >> 2) & 0x0F)
    priority = Priority(b0 & 0x03)
    threat_level = (b1 >> 6) & 0x03

    idx = 6
    u_len = body[idx]
    idx += 1
    unit_id = body[idx : idx + u_len].decode("utf-8", errors="replace")
    idx += u_len

    g_len = body[idx]
    idx += 1
    grid = body[idx : idx + g_len].decode("utf-8", errors="replace")
    idx += g_len

    s_hdr = body[idx]
    idx += 1
    is_comp = bool(s_hdr & 0x80)
    s_len = s_hdr & 0x7F
    s_bytes = body[idx : idx + s_len]
    if is_comp:
        summary_code = zlib.decompress(s_bytes).decode("utf-8", errors="replace")
    else:
        summary_code = s_bytes.decode("utf-8", errors="replace")

    return TacticalFrame(
        msg_type=msg_type,
        priority=priority,
        unit_id=unit_id,
        grid=grid,
        threat_level=threat_level,
        entity_count=entity_count,
        summary_code=summary_code,
        timestamp_offset_s=ts_offset,
    )
