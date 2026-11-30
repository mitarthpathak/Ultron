"""Tests for ultron_voice.py's own logic (no microphone, speaker or model needed).
Run from the repository root:

    python3 -m unittest discover tests
"""
import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ultron_voice as v  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


class FakeServer:
    """A tiny llama-server stand-in: /health and a streamed /v1/chat/completions."""

    def __init__(self, chunks=(), health=(200,)):
        self.chunks, self.health, self.requests = list(chunks), list(health), []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                code = outer.health.pop(0) if len(outer.health) > 1 else outer.health[0]
                self.send_response(code)
                self.end_headers()

            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in outer.chunks:
                    self.wfile.write(f"data: {c}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def delta(text):
    return json.dumps({"choices": [{"delta": {"content": text}}]})


class Sentences(unittest.TestCase):
    def test_streamed_pieces_become_sentences(self):
        pieces = ["Hel", "lo, creator. How", " are you? I'm", " fine! Mostly", "… no. Last bit"]
        # an ellipsis ends a spoken piece too: Piper pauses there
        self.assertEqual(list(v.sentences(pieces)),
                         ["Hello, creator.", "How are you?", "I'm fine!", "Mostly…", "no.", "Last bit"])

    def test_numbers_and_quotes(self):
        self.assertEqual(list(v.sentences(['It is 3.5 volts. He said "no." ', "Then left."])),
                         ["It is 3.5 volts.", 'He said "no."', "Then left."])

    def test_speakable(self):
        self.assertEqual(v.speakable("**Bold** move, `creator` 🤖 #1"), "Bold move, creator 1")
        self.assertEqual(v.speakable("  spaced \n out  "), "spaced out")


@unittest.skipUnless(np, "needs numpy")
class CutUtterance(unittest.TestCase):
    def blocks(self, *parts):
        out = []
        for level, n in parts:
            out += [np.full(v.BLOCK, level, dtype=np.float32) for _ in range(n)]
        return iter(out)

    def test_speech_is_cut_with_preroll(self):
        speech = v.cut_utterance(self.blocks((0.001, 20), (0.2, 30), (0.001, 40)), threshold=0.01)
        self.assertEqual(len(speech), 10 + 30 + 33)  # 0.3 s before, the speech, then the silence that ended it

    def test_click_is_skipped(self):
        speech = v.cut_utterance(self.blocks((0.2, 2), (0.001, 40), (0.2, 20), (0.001, 40)), threshold=0.01)
        self.assertEqual(sum(float(b[0]) > 0.01 for b in speech), 20)

    def test_nobody_spoke(self):
        self.assertIsNone(v.cut_utterance(self.blocks((0.001, 100)), threshold=0.01, wait_blocks=50))

    def test_custom_is_speech_overrides_rms(self):
        # Loud background blocks (0.4 RMS) must not trigger speech if is_speech says False.
        blocks = [np.full(v.BLOCK, 0.4, dtype=np.float32) for _ in range(50)]
        flags = iter([False] * 15 + [True] * 10 + [False] * 25)
        speech = v.cut_utterance(iter(blocks), threshold=0.01, silence_blocks=10, is_speech=lambda _: next(flags))
        self.assertIsNotNone(speech)
        self.assertEqual(len(speech), 10 + 10 + 10)


@unittest.skipUnless(np, "needs numpy")
class MicrophoneTests(unittest.TestCase):
    def _make_mic(self, rec_audio=None, frames=(), vad_probs=()):
        from types import SimpleNamespace
        from unittest import mock

        class FakeStream:
            def __init__(self):
                self._frames = iter(frames)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def read(self, n):
                return next(self._frames).reshape(n, 1), False

        fake_sd = SimpleNamespace(
            rec=lambda *a, **kw: rec_audio,
            wait=lambda: None,
            InputStream=lambda **kw: FakeStream(),
        )
        probs = iter(vad_probs)

        class FakeSession:
            def run(self, _names, feed):
                self.last_feed = feed
                p = next(probs, 0.0)
                return np.array([[p]], dtype=np.float32), feed["h"], feed["c"]

        fake_vad = SimpleNamespace(session=FakeSession()) if vad_probs else None
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}), \
             mock.patch.object(v, "_load_vad", return_value=fake_vad):
            return v.Microphone()

    def test_calibrate_skips_startup_transient_and_caps_threshold(self):
        settle = int(v.RATE * 0.5)
        n = int(v.RATE * 1.0)
        # Huge 0.5 startup pop during settle, then 0.3 DC-shifted noisy tail.
        rec = np.concatenate([
            np.full((settle, 1), 0.5, dtype=np.float32),
            np.full((n, 1), 0.3, dtype=np.float32),
        ])
        mic = self._make_mic(rec_audio=rec)
        noise = mic.calibrate(seconds=1.0)
        self.assertAlmostEqual(noise, 0.0, places=4)
        self.assertLessEqual(mic.threshold, 0.25)

    def test_calibrate_caps_threshold_even_on_loud_ac_noise(self):
        settle = int(v.RATE * 0.5)
        n = int(v.RATE * 1.0)
        t = np.arange(n, dtype=np.float32)
        ac = (0.4 * np.sin(2 * np.pi * 100 * t / v.RATE)).reshape(n, 1).astype(np.float32)
        rec = np.concatenate([np.zeros((settle, 1), dtype=np.float32), ac])
        mic = self._make_mic(rec_audio=rec)
        noise = mic.calibrate(seconds=1.0)
        self.assertGreater(noise, 0.2)
        self.assertEqual(mic.threshold, 0.25)

    def test_listen_uses_vad_even_with_noisy_background(self):
        noisy = np.full(v.VAD_BLOCK, 0.35, dtype=np.float32)
        frames = [noisy] * 80
        probs = [0.05] * 12 + [0.85] * 10 + [0.05] * 40
        mic = self._make_mic(frames=frames, vad_probs=probs)
        audio = mic.listen(wait_seconds=2)
        self.assertIsNotNone(audio)
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(audio.dtype, np.float32)

    def test_listen_returns_none_when_vad_sees_no_speech(self):
        noisy = np.full(v.VAD_BLOCK, 0.35, dtype=np.float32)
        frames = [noisy] * 80
        probs = [0.1] * 80
        mic = self._make_mic(frames=frames, vad_probs=probs)
        self.assertIsNone(mic.listen(wait_seconds=1))

    def test_clean_audio_removes_dc_and_subsonic_rumble_preserving_speech(self):
        t = np.arange(v.RATE, dtype=np.float32) / v.RATE
        rumble = 0.3 + 0.25 * np.sin(2 * np.pi * 20 * t)
        voice = 0.2 * np.sin(2 * np.pi * 400 * t)
        cleaned = v._clean_audio((rumble + voice).astype(np.float32))
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertLess(abs(float(np.mean(cleaned))), 0.01)
        # 400 Hz tone survives while 20 Hz rumble + DC offset are heavily attenuated.
        self.assertLess(float(np.sqrt(np.mean(v._clean_audio(rumble.astype(np.float32)) ** 2))), 0.03)
        self.assertGreater(float(np.sqrt(np.mean(cleaned ** 2))), 0.12)


class Server(unittest.TestCase):
    def test_stream_reply(self):
        fake = FakeServer([delta("Online"), delta(". "), json.dumps({"choices": []}), delta("For now.")])
        try:
            pieces = list(v.stream_reply(fake.url, [{"role": "user", "content": "hi"}], 0.7, 50))
        finally:
            fake.close()
        self.assertEqual("".join(pieces), "Online. For now.")
        self.assertTrue(fake.requests[0]["stream"])
        self.assertEqual(fake.requests[0]["max_tokens"], 50)

    def test_broken_stream_raises_an_error_the_loop_catches(self):
        fake = FakeServer([delta("Half"), "{not json"])
        try:
            with self.assertRaises(json.JSONDecodeError):
                list(v.stream_reply(fake.url, [], 0.7, 50))
        finally:
            fake.close()

    def test_wait_for_server_while_it_loads(self):
        fake = FakeServer(health=[503, 503, 200])
        try:
            self.assertTrue(v.wait_for_server(fake.url, seconds=5, poll=0.01))
        finally:
            fake.close()

    def test_wait_gives_up(self):
        fake = FakeServer(health=[503])
        try:
            self.assertFalse(v.wait_for_server(fake.url, seconds=0.05, poll=0.01))
            self.assertFalse(v.server_ok(fake.url))
        finally:
            fake.close()
        self.assertFalse(v.wait_for_server("http://127.0.0.1:9", seconds=0))


if __name__ == "__main__":
    unittest.main()
