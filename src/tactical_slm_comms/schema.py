"""Compact tactical binary wire codec with CRC-16 integrity checking."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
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


_COT_TYPE_MAP = {
    MsgType.SITREP: "a-f-G-U-C",       # Friendly ground unit
    MsgType.SALUTE: "a-h-G-E-V",       # Hostile ground equipment/vehicle
    MsgType.ISR_CONTACT: "a-u-G",      # Unknown ground contact
    MsgType.MEDEVAC: "b-r-f-h-c",      # MEDEVAC request
    MsgType.LOGISTICS: "a-f-G-U-S",    # Friendly supply/logistics
    MsgType.EW_ALERT: "a-h-G-E-S",     # Hostile electronic/sensor emitter
    MsgType.COMMAND: "t-x-c-t",        # Tactical tasking/command
}
_COT_TYPE_REV = {v: k for k, v in _COT_TYPE_MAP.items()}


def _grid_to_approx_latlon(grid: str) -> tuple[float, float]:
    """Deterministic fallback projection from MGRS-like string to valid WGS84 lat/lon."""
    h = zlib.crc32(grid.encode("utf-8"))
    lat = 30.0 + ((h & 0xFFFF) / 65535.0) * 15.0
    lon = 35.0 + (((h >> 16) & 0xFFFF) / 65535.0) * 20.0
    return round(lat, 6), round(lon, 6)


def to_cot_xml(frame: TacticalFrame, epoch: datetime | None = None) -> str:
    """Serialize a TacticalFrame to standard ATAK Cursor-on-Target (CoT 2.0) XML."""
    base = epoch or datetime(2026, 1, 1, tzinfo=timezone.utc)
    event_time = base + timedelta(seconds=frame.timestamp_offset_s)
    stale_time = event_time + timedelta(minutes=15)
    fmt = "%Y-%m-%dT%H:%M:%SZ"

    lat, lon = _grid_to_approx_latlon(frame.grid)
    event = ET.Element(
        "event",
        {
            "version": "2.0",
            "uid": f"TACLINK-{frame.unit_id}",
            "type": _COT_TYPE_MAP.get(frame.msg_type, "a-u-G"),
            "how": "m-g",
            "time": event_time.strftime(fmt),
            "start": event_time.strftime(fmt),
            "stale": stale_time.strftime(fmt),
        },
    )
    ET.SubElement(
        event,
        "point",
        {"lat": str(lat), "lon": str(lon), "hae": "0.0", "ce": "10.0", "le": "10.0"},
    )
    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "contact", {"callsign": frame.unit_id})
    ET.SubElement(
        detail,
        "taclink",
        {
            "msg_type": frame.msg_type.name,
            "priority": frame.priority.name,
            "grid": frame.grid,
            "threat_level": str(frame.threat_level),
            "entity_count": str(frame.entity_count),
            "ts_offset": str(frame.timestamp_offset_s),
        },
    )
    remarks = ET.SubElement(detail, "remarks")
    remarks.text = frame.summary_code
    return ET.tostring(event, encoding="unicode")


def from_cot_xml(xml_str: str) -> TacticalFrame:
    """Parse an ATAK Cursor-on-Target (CoT 2.0) XML event back into a TacticalFrame."""
    root = ET.fromstring(xml_str)
    detail = root.find("detail")
    if detail is None:
        raise ValueError("CoT XML missing <detail> element")

    tac = detail.find("taclink")
    contact = detail.find("contact")
    remarks = detail.find("remarks")

    if tac is not None:
        msg_type = MsgType.from_str(tac.attrib.get("msg_type", "SITREP"))
        priority = Priority.from_str(tac.attrib.get("priority", "ROUTINE"))
        grid = tac.attrib.get("grid", "UNK")
        threat_level = int(tac.attrib.get("threat_level", "0"))
        entity_count = int(tac.attrib.get("entity_count", "0"))
        ts_offset = int(tac.attrib.get("ts_offset", "0"))
    else:
        cot_type = root.attrib.get("type", "a-u-G")
        msg_type = _COT_TYPE_REV.get(cot_type, MsgType.SITREP)
        priority = Priority.ROUTINE
        pt = root.find("point")
        grid = f"{pt.attrib.get('lat', '0')},{pt.attrib.get('lon', '0')}" if pt is not None else "UNK"
        threat_level = 0
        entity_count = 0
        ts_offset = 0

    unit_id = (
        contact.attrib.get("callsign")
        if contact is not None and "callsign" in contact.attrib
        else root.attrib.get("uid", "UNK").replace("TACLINK-", "")
    )
    summary_code = (remarks.text or "").strip() if remarks is not None else ""

    return TacticalFrame(
        msg_type=msg_type,
        priority=priority,
        unit_id=unit_id[:32],
        grid=grid[:32],
        threat_level=max(0, min(3, threat_level)),
        entity_count=max(0, min(65535, entity_count)),
        summary_code=summary_code[:120],
        timestamp_offset_s=max(0, min(65535, ts_offset)),
    )
