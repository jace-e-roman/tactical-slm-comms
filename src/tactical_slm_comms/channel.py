"""DDIL (Denied, Degraded, Intermittent, Limited) tactical link simulator."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class ChannelResult:
    """Outcome of transmitting a payload over a DDIL tactical channel."""

    payload_bytes: int
    wire_bytes: int
    packets_total: int
    packets_delivered: int
    packets_dropped: int
    bit_flips: int
    transmission_time_ms: float
    goodput_bps: float
    complete_delivery: bool
    received_bytes: bytes


class DDILChannel:
    """Simulates a bandwidth-limited, lossy tactical radio/SATCOM link."""

    def __init__(
        self,
        baud_rate_bps: int = 1200,
        mtu_bytes: int = 64,
        header_overhead_bytes: int = 4,
        packet_loss_rate: float = 0.0,
        bit_error_rate: float = 0.0,
    ) -> None:
        if baud_rate_bps <= 0:
            raise ValueError("baud_rate_bps must be positive")
        if mtu_bytes <= 0:
            raise ValueError("mtu_bytes must be positive")
        self.baud_rate_bps = baud_rate_bps
        self.mtu_bytes = mtu_bytes
        self.header_overhead_bytes = header_overhead_bytes
        self.packet_loss_rate = packet_loss_rate
        self.bit_error_rate = bit_error_rate

    def transmit(self, payload: bytes, seed: int | None = None) -> ChannelResult:
        rng = random.Random(seed)
        if not payload:
            return ChannelResult(
                payload_bytes=0,
                wire_bytes=0,
                packets_total=0,
                packets_delivered=0,
                packets_dropped=0,
                bit_flips=0,
                transmission_time_ms=0.0,
                goodput_bps=0.0,
                complete_delivery=True,
                received_bytes=b"",
            )

        chunks = [payload[i : i + self.mtu_bytes] for i in range(0, len(payload), self.mtu_bytes)]
        packets_total = len(chunks)
        wire_bytes = sum(len(c) + self.header_overhead_bytes for c in chunks)

        delivered_chunks: list[bytes] = []
        packets_dropped = 0
        bit_flips = 0

        for chunk in chunks:
            if self.packet_loss_rate > 0.0 and rng.random() < self.packet_loss_rate:
                packets_dropped += 1
                continue

            if self.bit_error_rate > 0.0:
                buf = bytearray(chunk)
                for i in range(len(buf)):
                    for bit in range(8):
                        if rng.random() < self.bit_error_rate:
                            buf[i] ^= 1 << bit
                            bit_flips += 1
                delivered_chunks.append(bytes(buf))
            else:
                delivered_chunks.append(chunk)

        received_bytes = b"".join(delivered_chunks)
        transmission_time_ms = (wire_bytes * 8.0 / self.baud_rate_bps) * 1000.0
        goodput_bps = (
            (len(received_bytes) * 8.0) / (transmission_time_ms / 1000.0)
            if transmission_time_ms > 0
            else 0.0
        )

        return ChannelResult(
            payload_bytes=len(payload),
            wire_bytes=wire_bytes,
            packets_total=packets_total,
            packets_delivered=packets_total - packets_dropped,
            packets_dropped=packets_dropped,
            bit_flips=bit_flips,
            transmission_time_ms=round(transmission_time_ms, 2),
            goodput_bps=round(goodput_bps, 2),
            complete_delivery=(packets_dropped == 0 and bit_flips == 0),
            received_bytes=received_bytes,
        )

    def transmit_arq(
        self,
        payload: bytes,
        max_retries: int = 5,
        use_fec: bool = False,
        seed: int | None = None,
    ) -> dict:
        """Simulate stop-and-wait/selective ARQ retransmission per MTU packet until delivered or max_retries."""
        from .fec import fec_encode, fec_decode

        rng = random.Random(seed)
        wire_payload = fec_encode(payload) if use_fec else payload
        chunks = [wire_payload[i : i + self.mtu_bytes] for i in range(0, len(wire_payload), self.mtu_bytes)]

        total_tx_packets = 0
        total_wire_bytes = 0
        fec_corrected_bits = 0
        failed_packets = 0
        recovered_chunks: list[bytes] = []

        for chunk in chunks:
            delivered = False
            for _attempt in range(max_retries + 1):
                total_tx_packets += 1
                total_wire_bytes += len(chunk) + self.header_overhead_bytes

                if self.packet_loss_rate > 0.0 and rng.random() < self.packet_loss_rate:
                    continue

                buf = bytearray(chunk)
                flips = 0
                if self.bit_error_rate > 0.0:
                    for i in range(len(buf)):
                        for bit in range(8):
                            if rng.random() < self.bit_error_rate:
                                buf[i] ^= 1 << bit
                                flips += 1

                if use_fec:
                    decoded_chunk, corr = fec_decode(bytes(buf))
                    fec_corrected_bits += corr
                    # Check if FEC successfully recovered the exact chunk
                    orig_plain, _ = fec_decode(chunk)
                    if decoded_chunk == orig_plain:
                        recovered_chunks.append(decoded_chunk)
                        delivered = True
                        break
                else:
                    if flips == 0:
                        recovered_chunks.append(bytes(buf))
                        delivered = True
                        break

            if not delivered:
                failed_packets += 1

        total_air_time_ms = (total_wire_bytes * 8.0 / self.baud_rate_bps) * 1000.0
        return {
            "success": failed_packets == 0,
            "use_fec": use_fec,
            "initial_packets": len(chunks),
            "total_tx_packets": total_tx_packets,
            "failed_packets": failed_packets,
            "total_wire_bytes": total_wire_bytes,
            "total_air_time_ms": round(total_air_time_ms, 2),
            "fec_corrected_bits": fec_corrected_bits,
            "recovered_bytes": len(b"".join(recovered_chunks)),
        }


class GilbertElliottChannel:
    """Two-state Markov burst-error/fade channel (Gilbert 1960; Elliott 1963).

    Models correlated RF fading and jamming bursts with a Good (G) state and
    a Bad (B) burst state, paired with per-packet ARQ and optional Hamming(7,4) FEC.
    """

    def __init__(
        self,
        baud_rate_bps: int = 1200,
        mtu_bytes: int = 64,
        header_overhead_bytes: int = 4,
        p_g2b: float = 0.06,
        p_b2g: float = 0.24,
        loss_good: float = 0.02,
        loss_bad: float = 0.55,
        ber_good: float = 0.0002,
        ber_bad: float = 0.004,
    ) -> None:
        self.baud_rate_bps = baud_rate_bps
        self.mtu_bytes = mtu_bytes
        self.header_overhead_bytes = header_overhead_bytes
        self.p_g2b = p_g2b
        self.p_b2g = p_b2g
        self.loss_good = loss_good
        self.loss_bad = loss_bad
        self.ber_good = ber_good
        self.ber_bad = ber_bad

    @property
    def steady_state_bad(self) -> float:
        denom = self.p_g2b + self.p_b2g
        return self.p_g2b / denom if denom > 0 else 0.0

    @property
    def mean_burst_packets(self) -> float:
        return 1.0 / self.p_b2g if self.p_b2g > 0 else float("inf")

    def transmit_arq(
        self,
        payload: bytes,
        max_retries: int = 10,
        use_fec: bool = False,
        seed: int | None = None,
    ) -> dict:
        from .fec import fec_encode, fec_decode

        rng = random.Random(seed)
        wire_payload = fec_encode(payload) if use_fec else payload
        chunks = [wire_payload[i : i + self.mtu_bytes] for i in range(0, len(wire_payload), self.mtu_bytes)]

        # Initialize state from stationary distribution
        in_bad = rng.random() < self.steady_state_bad
        total_tx_packets = 0
        total_wire_bytes = 0
        fec_corrected_bits = 0
        failed_packets = 0
        bad_state_tx = 0

        for chunk in chunks:
            delivered = False
            for _attempt in range(max_retries + 1):
                # Advance two-state Markov chain
                if in_bad:
                    if rng.random() < self.p_b2g:
                        in_bad = False
                else:
                    if rng.random() < self.p_g2b:
                        in_bad = True

                total_tx_packets += 1
                total_wire_bytes += len(chunk) + self.header_overhead_bytes
                if in_bad:
                    bad_state_tx += 1

                p_loss = self.loss_bad if in_bad else self.loss_good
                ber = self.ber_bad if in_bad else self.ber_good

                if p_loss > 0.0 and rng.random() < p_loss:
                    continue

                buf = bytearray(chunk)
                flips = 0
                if ber > 0.0:
                    for i in range(len(buf)):
                        for bit in range(8):
                            if rng.random() < ber:
                                buf[i] ^= 1 << bit
                                flips += 1

                if use_fec:
                    decoded_chunk, corr = fec_decode(bytes(buf))
                    fec_corrected_bits += corr
                    orig_plain, _ = fec_decode(chunk)
                    if decoded_chunk == orig_plain:
                        delivered = True
                        break
                else:
                    if flips == 0:
                        delivered = True
                        break

            if not delivered:
                failed_packets += 1

        total_air_time_ms = (total_wire_bytes * 8.0 / self.baud_rate_bps) * 1000.0
        return {
            "success": failed_packets == 0,
            "use_fec": use_fec,
            "initial_packets": len(chunks),
            "total_tx_packets": total_tx_packets,
            "failed_packets": failed_packets,
            "bad_state_tx": bad_state_tx,
            "total_wire_bytes": total_wire_bytes,
            "total_air_time_ms": round(total_air_time_ms, 2),
            "fec_corrected_bits": fec_corrected_bits,
        }
