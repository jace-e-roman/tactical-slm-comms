"""Unit tests for tactical_slm_comms."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.schema import TacticalFrame, MsgType, Priority, encode_frame, decode_frame, to_cot_xml, from_cot_xml
from tactical_slm_comms.channel import DDILChannel, GilbertElliottChannel
from tactical_slm_comms.compressor import RawCodec, ZlibCodec, LzmaCodec, RegexCodec, _parse_json_object, _regex_fallback_frame
from tactical_slm_comms.dataset import TACTICAL_DATASET
from tactical_slm_comms.evaluator import evaluate_fidelity, summarize_evals
from tactical_slm_comms.fec import fec_encode, fec_decode
from tactical_slm_comms.arithmetic_codec import arithmetic_encode_tokens, arithmetic_decode_tokens
from tactical_slm_comms.mgrs import mgrs_to_latlon


class TestSchemaAndWireCodec(unittest.TestCase):
    def test_round_trip(self) -> None:
        frame = TacticalFrame(
            msg_type=MsgType.SALUTE,
            priority=Priority.IMMEDIATE,
            unit_id="ALPHA-2",
            grid="38SMB44812903",
            threat_level=2,
            entity_count=4,
            summary_code="4x armored NW hwy7; req AT overwatch",
            timestamp_offset_s=1234,
        )
        pkt = encode_frame(frame)
        self.assertLess(len(pkt), 70)
        decoded = decode_frame(pkt)
        self.assertEqual(decoded, frame)

    def test_crc_detects_corruption(self) -> None:
        frame = TacticalFrame(
            msg_type=MsgType.MEDEVAC,
            priority=Priority.FLASH,
            unit_id="BRAVO-1",
            grid="38SMB51203340",
            threat_level=3,
            entity_count=2,
            summary_code="2x urgent hoist",
        )
        pkt = bytearray(encode_frame(frame))
        pkt[4] ^= 0x01  # flip 1 bit
        with self.assertRaises(ValueError):
            decode_frame(bytes(pkt))

    def test_cot_xml_round_trip(self) -> None:
        frame = TacticalFrame(
            msg_type=MsgType.ISR_CONTACT,
            priority=Priority.IMMEDIATE,
            unit_id="HAWK-7",
            grid="38SMB77215509",
            threat_level=3,
            entity_count=2,
            summary_code="2x SAM radar in treeline",
            timestamp_offset_s=420,
        )
        xml_str = to_cot_xml(frame)
        self.assertIn('type="a-u-G"', xml_str)
        self.assertIn('callsign="HAWK-7"', xml_str)
        parsed = from_cot_xml(xml_str)
        self.assertEqual(parsed, frame)

    def test_mgrs_to_latlon_accuracy(self) -> None:
        # 38SMB44812903 is in central Iraq (~32.80N, 44.41E)
        lat, lon = mgrs_to_latlon("38SMB44812903")
        self.assertAlmostEqual(lat, 32.80, delta=0.05)
        self.assertAlmostEqual(lon, 44.41, delta=0.05)
        # 18SUJ23370651 is the Washington Monument (~38.8895N, -77.0353W)
        lat2, lon2 = mgrs_to_latlon("18SUJ23370651")
        self.assertAlmostEqual(lat2, 38.8895, delta=0.01)
        self.assertAlmostEqual(lon2, -77.0353, delta=0.01)
        with self.assertRaises(ValueError):
            mgrs_to_latlon("INVALID")

    def test_regex_codec_and_dataset_size(self) -> None:
        self.assertEqual(len(TACTICAL_DATASET), 40)
        res = RegexCodec().run(TACTICAL_DATASET[0].raw_text)
        self.assertIsNotNone(res.frame)
        self.assertEqual(res.frame.unit_id, "ALPHA-2")


class TestDDILChannel(unittest.TestCase):
    def test_clean_channel_timing(self) -> None:
        ch = DDILChannel(baud_rate_bps=1200, mtu_bytes=64, header_overhead_bytes=4)
        res = ch.transmit(b"A" * 60, seed=1)
        self.assertTrue(res.complete_delivery)
        self.assertEqual(res.packets_total, 1)
        self.assertEqual(res.wire_bytes, 64)
        self.assertAlmostEqual(res.transmission_time_ms, (64 * 8 / 1200) * 1000.0, places=1)

    def test_lossy_channel_drops(self) -> None:
        ch = DDILChannel(baud_rate_bps=1200, mtu_bytes=32, packet_loss_rate=1.0)
        res = ch.transmit(b"X" * 64, seed=1)
        self.assertFalse(res.complete_delivery)
        self.assertEqual(res.packets_dropped, 2)
        self.assertEqual(res.received_bytes, b"")

    def test_hamming_fec_corrects_single_bit_errors(self) -> None:
        payload = b"ALPHA-2@38SMB"
        enc = bytearray(fec_encode(payload))
        # Inject 1 bit error in every codeword byte
        for i in range(len(enc)):
            enc[i] ^= 1 << (i % 7)
        dec, corrected = fec_decode(bytes(enc))
        self.assertEqual(dec, payload)
        self.assertEqual(corrected, len(enc))

    def test_arq_with_fec_recovers_noisy_link(self) -> None:
        ch = DDILChannel(baud_rate_bps=1200, mtu_bytes=32, packet_loss_rate=0.1, bit_error_rate=0.002)
        res = ch.transmit_arq(b"SALUTE:4xT72", max_retries=5, use_fec=True, seed=7)
        self.assertTrue(res["success"])
        self.assertGreater(res["total_air_time_ms"], 0.0)

    def test_gilbert_elliott_channel(self) -> None:
        ge = GilbertElliottChannel(baud_rate_bps=1200, p_g2b=0.1, p_b2g=0.25)
        self.assertAlmostEqual(ge.steady_state_bad, 0.1 / 0.35, places=4)
        self.assertAlmostEqual(ge.mean_burst_packets, 4.0, places=4)
        res = ge.transmit_arq(b"ALPHA-2@38SMB44812903:4xBMP", max_retries=12, use_fec=True, seed=42)
        self.assertTrue(res["success"])
        self.assertGreater(res["total_tx_packets"], 0)


class TestCodecsAndEvaluator(unittest.TestCase):
    def test_baselines_and_eval(self) -> None:
        ch = DDILChannel(baud_rate_bps=1200)
        sample = TACTICAL_DATASET[0]
        for codec in (RawCodec(), ZlibCodec(), LzmaCodec()):
            res = codec.run(sample.raw_text)
            self.assertEqual(res.reconstructed_text, sample.raw_text)
            ev = evaluate_fidelity(sample, res, ch)
            self.assertEqual(ev.keyword_recall, 1.0)
            summary = summarize_evals([ev])
            self.assertEqual(summary.num_samples, 1)

    def test_json_parser_and_fallback(self) -> None:
        obj = _parse_json_object('```json\n{"msg_type": "SALUTE", "unit_id": "ALPHA-2"}\n```')
        self.assertEqual(obj["msg_type"], "SALUTE")
        fb = _regex_fallback_frame(TACTICAL_DATASET[0].raw_text)
        self.assertEqual(fb.unit_id, "ALPHA-2")
        self.assertEqual(fb.grid, "38SMB44812903")

    def test_arithmetic_coder_exact_round_trip(self) -> None:
        import numpy as np

        vocab = 32
        tokens = [3, 14, 15, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9]

        def make_dummy():
            state = [0]

            def _prov(tok: int, step_only: bool) -> np.ndarray:
                if step_only:
                    state[0] = (state[0] + tok + 1) % 97
                rng = np.random.default_rng(state[0])
                return rng.normal(size=vocab).astype(np.float32)

            return _prov

        payload = arithmetic_encode_tokens(tokens, make_dummy(), vocab)
        decoded = arithmetic_decode_tokens(payload, make_dummy(), vocab)
        self.assertEqual(decoded, tokens)


if __name__ == "__main__":
    unittest.main()
