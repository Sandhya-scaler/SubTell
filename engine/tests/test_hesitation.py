"""
Hesitation detection tests. No camera, microphone, internet or API key needed:

    cd engine && venv/bin/python -m unittest -v

A virtual clock drives the real sensor maths, fusion and agent gate with a drawn face
and a synthetic voice.
"""
import json
import os
import unittest
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")

from core.agent import SubtellAgent
from core.calibrator import CLUSTER_BASE, CUE_POINTS, BaselineCalibrator
from sensors.audio import NO_SPEECH_YET_SEC, SAMPLE_RATE, AudioSensor
from sensors.vision import LEFT_EYE, RIGHT_EYE, FaceMetrics

SLIGHT_HESITATION, HIGH_TENSION = 58, 75  # same limits as desktop/src/App.jsx
NUDGE_AT = 62                             # same limit as server.py
ASPECT = 16 / 9
CHUNK = 800


def draw_face(press=0.0, mouth=0.0, gaze_deg=0.0, brow=0.0, eyes_shut=0.0, turned=0.0,
              shift=(0.0, 0.0), scale=1.0):
    """Only the landmarks SubTell reads, in frame-height units, plus blendshapes."""
    p = np.zeros((478, 2))
    thick = 0.030 * (1 - 0.25 * press)
    p[[33, 133, 362, 263]] = [(-0.15, 0), (-0.05, 0), (0.05, 0), (0.15, 0)]
    lid = 0.015 * (1 - 0.9 * eyes_shut)
    for eye in (LEFT_EYE, RIGHT_EYE):
        outer, top_1, top_2, inner, bottom_2, bottom_1 = eye
        a, b = p[outer], p[inner]
        for top, bottom, at in ((top_1, bottom_1, 0.3), (top_2, bottom_2, 0.7)):
            p[top] = a + (b - a) * at - (0, lid)
            p[bottom] = a + (b - a) * at + (0, lid)
    iris = np.sin(np.radians(gaze_deg)) / 2.5 * 0.10
    p[468], p[473] = (-0.10 + iris, 0), (0.10 + iris, 0)
    half_brow = 0.050 * (1 - brow)
    p[107], p[336] = (-half_brow, -0.06), (half_brow, -0.06)
    p[1] = (0.30 * turned, 0.10)
    gap = 0.10 * mouth
    p[78], p[308], p[13], p[14] = (-0.05, 0.2), (0.05, 0.2), (0, 0.2 - gap / 2), (0, 0.2 + gap / 2)
    p[0], p[17] = p[13] - (0, thick / 2), p[14] + (0, thick / 2)
    p = p * scale + np.array(shift) + (0.9, 0.5)
    shapes = {
        "mouthPressLeft": 0.10 + 0.5 * press, "mouthPressRight": 0.10 + 0.5 * press,
        "eyeBlinkLeft": 0.05 + 0.8 * eyes_shut, "eyeBlinkRight": 0.05 + 0.8 * eyes_shut,
    }
    return p, shapes


def as_landmarks(points):
    return [SimpleNamespace(x=x / ASPECT, y=y) for x, y in points]


def fake_voice_end(samples):
    """Stands in for the voice model, which rightly refuses to call a synthetic tone a voice."""
    return len(samples) / SAMPLE_RATE if np.sqrt(np.mean(samples ** 2)) > 0.012 else None


class Person:
    """Someone in front of SubTell, simulated at 20 audio chunks, 10 frames and 5 fusion ticks a second."""

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.now = 1000.0
        self.step = 0
        self.phase = 0.0
        self.head = np.zeros(2)
        self.next_blink = self.now + 2
        self.face = FaceMetrics(target_fps=10)
        self.audio = AudioSensor(confirm_voice=fake_voice_end)
        self.calibrator = BaselineCalibrator(warmup_samples=15)
        self.vision = {}

    def _voice(self, hz, level):
        steps = 2 * np.pi * hz / SAMPLE_RATE * np.arange(1, CHUNK + 1) + self.phase
        self.phase = steps[-1] % (2 * np.pi)
        tone = sum(np.sin(k * steps) / k for k in range(1, 9))
        return (level * tone).astype(np.float32)

    def live(self, seconds, talking=False, hz=140.0, level=0.1, moving=None, blink_every=None, **face):
        """`hz` and `level` may be functions of the progress from 0 to 1. Returns every fusion result."""
        results = []
        moving = talking if moving is None else moving
        chunks = round(seconds * 20)
        wobble = self.rng.normal(0, 4)
        for i in range(chunks):
            self.step += 1
            self.now += 0.05
            at = i / chunks
            if talking:
                chunk = self._voice((hz(at) if callable(hz) else hz) + wobble,
                                    level(at) if callable(level) else level * self.rng.uniform(0.8, 1.2))
            else:
                chunk = self.rng.normal(0, 0.001, CHUNK)
            voice = self.audio.analyze_chunk(chunk, self.now)

            if self.step % 2 == 0:
                # Heads drift a little even in silence, and more while talking
                self.head += self.rng.normal(0, 0.006 if moving else 0.003, 2) - 0.05 * self.head
                shut = self.now >= self.next_blink
                if shut:
                    self.next_blink = self.now + (blink_every or self.rng.uniform(2.5, 5))
                elif blink_every:
                    self.next_blink = min(self.next_blink, self.now + blink_every)
                mouth = self.rng.uniform(0, 0.3) if talking else 0.0
                points, shapes = draw_face(mouth=mouth, eyes_shut=float(shut), shift=self.head, **face)
                points = points + self.rng.normal(0, 0.0004, points.shape)
                self.vision = self.face.analyze(as_landmarks(points), shapes, ASPECT, self.now)
            if self.step % 4 == 0:
                results.append(self.calibrator.process(self.now, self.vision, voice))
        return results

    def warm_up(self):
        for _ in range(6):
            self.live(3, talking=True)
            self.live(0.5)
        return self


def peak(results):
    return max(r["friction_score"] for r in results)


def agent_with(reply):
    """A real agent whose Groq client is replaced. `calls` collects the prompts."""
    agent, calls = SubtellAgent(friction_threshold=NUDGE_AT, cooldown_sec=30), []

    def create(**kwargs):
        calls.append(kwargs["messages"][0]["content"])
        message = SimpleNamespace(content=json.dumps(reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return agent, calls


TIP = {"should_alert": True, "nudge": "Pause and check in", "reason": "They went quiet.", "topic": "Start date"}


class CalmStates(unittest.TestCase):
    def test_sitting_silently_stays_calm(self):
        for seed in range(5):
            self.assertLess(peak(Person(seed).live(60)), 20)

    def test_listening_stays_calm_even_with_a_busy_face(self):
        for seed in range(5):
            person = Person(seed).warm_up()
            person.live(6)
            busy = person.live(20, press=1.0, gaze_deg=25, brow=0.12, blink_every=0.5)
            self.assertLess(peak(busy), 20)

    def test_ordinary_talk_with_pauses_stays_calm(self):
        scores = []
        for seed in range(5):
            person = Person(seed).warm_up()
            for pause in (0.4, 1.0, 2.0, 2.8, 1.5, 5.0):
                scores += [r["friction_score"] for r in person.live(4, talking=True) + person.live(pause)]
        self.assertLess(np.mean(np.array(scores) >= SLIGHT_HESITATION), 0.01)

    def test_calibration_takes_8_to_10_seconds(self):
        results = Person().live(12)
        ready = next(i for i, r in enumerate(results) if r["calibrated"]) * 0.2
        self.assertTrue(8 <= ready <= 10, ready)


class CueClusters(unittest.TestCase):
    def test_lip_press_and_pause_raise_the_score_and_trigger_the_agent(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                results = Person(seed).warm_up().live(2.5, press=1.0)
                best = max(results, key=lambda r: r["friction_score"])
                self.assertGreaterEqual(best["friction_score"], NUDGE_AT)
                self.assertGreaterEqual(best["independent_cues"], 2)
                self.assertLessEqual({"lip_press", "pause"}, set(best["cues"]))
                agent, calls = agent_with(TIP)
                tip = agent.evaluate(
                    best["friction_score"], best["cues"], best["independent_cues"],
                    "Could you start in the first week of March?")
                self.assertEqual(tip["nudge"], "Pause and check in")
                self.assertIn("Lips pressed tight", calls[0])

    def test_reacts_within_about_a_second_of_the_voice_stopping(self):
        results = Person().warm_up().live(2.5, press=1.0)
        first = next(i for i, r in enumerate(results) if r["friction_score"] >= NUDGE_AT)
        self.assertLessEqual((first + 1) * 0.2, 1.2)

    def test_other_cues_also_pair_with_a_pause(self):
        for cue, face in {
            "gaze": {"gaze_deg": 25}, "brow_pinch": {"brow": 0.15}, "blink_burst": {"blink_every": 0.4},
        }.items():
            with self.subTest(cue=cue):
                person = Person().warm_up()
                results = person.live(1, talking=True, **face) + person.live(2.5, **face)
                self.assertTrue(any({cue, "pause"} <= set(r["cues"]) for r in results))
                self.assertGreaterEqual(peak(results), SLIGHT_HESITATION)

    def test_one_cue_alone_never_raises_the_score(self):
        person = Person().warm_up()
        talking = person.live(4, talking=True, press=1.0, gaze_deg=0)  # lips move: no press either
        self.assertLess(peak(talking), 20)
        for cue in CUE_POINTS:
            calibrator = BaselineCalibrator()
            calibrator.triggers.append((0.0, cue, 1.0))
            self.assertEqual(calibrator._cluster_score(), 0.0)

    def test_cues_more_than_1_5_seconds_apart_do_not_combine(self):
        audio = {"timestamp": 0.0, "is_speaking": True, "silence_gap_sec": 0.0,
                 "pitch_hz": 0.0, "volume": 0.0, "phrase": None}
        for apart, expected in ((1.0, True), (2.0, False)):
            calibrator = BaselineCalibrator()
            calibrator._samples = calibrator.warmup_samples
            calibrator.triggers.append((10.0, "lip_press", 1.0))
            calibrator.triggers.append((10.0 + apart, "gaze", 1.0))
            score = calibrator.process(10.0 + apart, {}, audio)["friction_score"]
            self.assertEqual(score >= SLIGHT_HESITATION, expected, apart)

    def test_turning_away_is_one_cue_not_several(self):
        person = Person().warm_up()
        turned = person.live(1, talking=True, turned=0.5, press=1.0, brow=0.4)
        self.assertEqual(set(turned[-1]["cues"]) - {"pitch"}, {"gaze"})
        self.assertLess(peak(turned), 20)
        self.assertIn("gaze", person.live(1.5, turned=0.5)[-1]["cues"])

    def test_head_freeze_and_pause_count_as_one_signal(self):
        calibrator = BaselineCalibrator()
        calibrator.triggers.extend([(0.0, "pause", 1.0), (0.0, "freeze", 1.0)])
        self.assertEqual(calibrator._cluster_score(), 0.0)
        calibrator.triggers.append((0.0, "lip_press", 1.0))
        self.assertGreaterEqual(calibrator._cluster_score(), NUDGE_AT)

    def test_a_normal_end_of_turn_stays_calm_until_another_cue_joins(self):
        calibrator = BaselineCalibrator()
        for cue in ("pause", "freeze", "voice_drop", "uptalk"):
            calibrator.triggers.append((0.0, cue, 1.0))
        self.assertTrue(0 < calibrator._cluster_score() < SLIGHT_HESITATION)
        calibrator.triggers.append((0.0, "brow_pinch", 1.0))
        self.assertGreaterEqual(calibrator._cluster_score(), NUDGE_AT)

    def test_a_voice_that_stays_raised_pairs_with_a_pause(self):
        person = Person().warm_up()
        self.assertNotIn("pitch", person.live(0.6, talking=True, hz=210)[-1]["cues"])  # just a high start
        person.live(6)
        results = person.live(2, talking=True, hz=210) + person.live(1.5)
        self.assertTrue(any({"pitch", "pause"} <= set(r["cues"]) for r in results))
        self.assertGreaterEqual(peak(results), SLIGHT_HESITATION)

    def test_high_tension_needs_three_cues(self):
        top = sorted(CUE_POINTS.values(), reverse=True)
        self.assertLess(CLUSTER_BASE + sum(top[:2]), HIGH_TENSION)
        person = Person().warm_up()
        self.assertGreaterEqual(peak(person.live(2.5, press=1.0, gaze_deg=25, brow=0.15)), HIGH_TENSION)

    def test_score_fades_smoothly_back_to_calm(self):
        person = Person().warm_up()
        person.live(2.5, press=1.0, gaze_deg=25)
        scores = [r["friction_score"] for r in person.live(6)]
        self.assertTrue(all(b <= a for a, b in zip(scores[3:], scores[4:])), scores)
        self.assertEqual(scores[-1], 0)

    def test_agent_gate(self):
        said = "Could you start in March?"
        agent, calls = agent_with(TIP)
        self.assertIsNone(agent.evaluate(70, {"pause": 1.0}, 1, said))
        self.assertIsNone(agent.evaluate(50, {"pause": 1.0, "gaze": 1.0}, 2, said))
        self.assertIsNone(agent.evaluate(70, {"pause": 1.0, "gaze": 1.0}, 2, ""))
        self.assertEqual(calls, [])
        self.assertIsNotNone(agent.evaluate(70, {"pause": 1.0, "gaze": 1.0}, 2, said))
        self.assertIsNone(agent.evaluate(70, {"pause": 1.0, "gaze": 1.0}, 2, said))  # cooldown

    def test_agent_is_not_asked_again_right_after_saying_no(self):
        agent, calls = agent_with({**TIP, "should_alert": False})
        for _ in range(5):
            self.assertIsNone(agent.evaluate(70, {"pause": 1.0, "gaze": 1.0}, 2, "Could you start in March?"))
        self.assertEqual(len(calls), 1)


class Vision(unittest.TestCase):
    def read(self, seconds=1.0, metrics=None, start=0.0, **face):
        metrics = metrics or FaceMetrics(target_fps=10)
        for i in range(round(seconds * 10)):
            points, shapes = draw_face(**face)
            reading = metrics.analyze(as_landmarks(points), shapes, ASPECT, start + (i + 1) * 0.1)
        return reading

    def test_lip_press_needs_closed_lips_and_pressure(self):
        self.assertLess(self.read()["lip_press"], 0.15)                     # resting mouth
        self.assertGreater(self.read(press=1.0)["lip_press"], 0.5)          # pressed
        self.assertLess(self.read(press=1.0, mouth=0.3)["lip_press"], 0.1)  # talking or laughing

    def test_gaze_is_measured_in_degrees(self):
        for angle in (-25, 0, 15, 25):
            self.assertAlmostEqual(self.read(gaze_deg=angle)["gaze_x"], angle, delta=0.5)

    def test_blinks_are_counted_for_3_seconds_and_looking_down_is_not_a_blink(self):
        metrics, now = FaceMetrics(target_fps=10), 0.0

        def look(seconds, **face):
            nonlocal now
            reading = self.read(seconds, metrics, now, **face)
            now += seconds
            return reading

        look(2)
        for _ in range(4):
            look(0.1, eyes_shut=1.0)
            reading = look(0.3)
        self.assertEqual((reading["blinks_3s"], reading["blink_burst"]), (4, 1.0))
        self.assertEqual(look(3.5)["blinks_3s"], 0)
        look(1.5, eyes_shut=0.6)
        self.assertEqual(look(0.5)["blinks_3s"], 0)

    def test_head_speed_does_not_depend_on_distance_to_the_camera(self):
        speeds = []
        for scale in (1.0, 0.5):
            metrics = FaceMetrics(target_fps=10)
            for i in range(10):
                points, shapes = draw_face(scale=scale, shift=(i * 0.01 * scale, 0))
                reading = metrics.analyze(as_landmarks(points), shapes, ASPECT, i * 0.1)
            speeds.append(reading["head_speed"])
        self.assertGreater(speeds[0], 0.2)
        self.assertAlmostEqual(*speeds, places=3)

    def test_every_reading_has_a_timestamp(self):
        self.assertAlmostEqual(self.read(start=50.0)["timestamp"], 51.0)


class Audio(unittest.TestCase):
    def test_speech_start_end_and_pause_timing(self):
        person = Person()
        person.live(1)
        self.assertEqual(person.audio.analyze_chunk(np.zeros(CHUNK), person.now)["silence_gap_sec"], NO_SPEECH_YET_SEC)
        person.live(2, talking=True)
        person.live(1)
        voice = person.audio.analyze_chunk(np.zeros(CHUNK), person.now)
        self.assertAlmostEqual(voice["speech_start"], 1001.0, delta=0.11)
        self.assertAlmostEqual(voice["speech_end"], 1003.0, delta=0.06)
        self.assertAlmostEqual(voice["silence_gap_sec"], 1.0, delta=0.06)

    def test_a_short_breath_is_not_a_pause(self):
        person = Person().warm_up()
        person.live(4, talking=True)  # warm-up ends in a pause of its own
        for breath in (0.4, 0.5, 0.6):
            cues = [set(r["cues"]) for r in person.live(breath) + person.live(3, talking=True)]
            self.assertFalse(any("pause" in c for c in cues), breath)

    def test_pause_score_window(self):
        strength = BaselineCalibrator._pause_strength
        for gap in (0.0, 0.6, 3.1, 3.6, 60.0, NO_SPEECH_YET_SEC):
            self.assertEqual(strength(gap), 0.0, gap)
        for gap in (0.7, 1.5, 3.0):
            self.assertGreaterEqual(strength(gap), 0.5, gap)

    def phrase(self, **voice):
        person = Person()
        person.live(0.5)
        person.live(1.5, talking=True, **voice)
        person.live(0.5)
        return person.audio.phrase

    def test_voice_trailing_off(self):
        self.assertLess(self.phrase()["energy_drop"], 0.3)
        self.assertGreater(self.phrase(level=lambda at: 0.1 * (1 - 0.85 * at))["energy_drop"], 0.5)

    def test_rising_and_falling_endings(self):
        self.assertGreater(self.phrase(hz=lambda at: 140 + 70 * max(0, at - 0.6) / 0.4)["pitch_slope"], 5)
        self.assertLess(self.phrase(hz=lambda at: 170 - 50 * at)["pitch_slope"], 0)
        self.assertAlmostEqual(self.phrase(hz=140)["pitch_slope"], 0, delta=1)

    def test_room_noise_is_not_speech(self):
        """Uses the real voice model that ships with faster-whisper."""
        rng, t = np.random.default_rng(0), np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
        typing = rng.normal(0, 0.001, len(t))
        for at in range(0, len(t) - 800, 2900):
            typing[at:at + 800] += 0.15 * rng.normal(0, 1, 800) * np.exp(-np.arange(800) / 120)
        noises = {
            "typing": typing,
            "hum": 0.05 * np.sin(2 * np.pi * 120 * t),
            "fan": rng.normal(0, 0.03, len(t)),
            "beep": 0.1 * np.sin(2 * np.pi * 800 * t),
        }
        sensor = AudioSensor()
        for name, sound in noises.items():
            with self.subTest(noise=name):
                sensor.reset()
                for i in range(len(sound) // CHUNK):
                    voice = sensor.analyze_chunk(sound[i * CHUNK:(i + 1) * CHUNK], i * 0.05)
                    self.assertFalse(voice["is_speaking"])
                self.assertEqual(voice["silence_gap_sec"], NO_SPEECH_YET_SEC)


if __name__ == "__main__":
    unittest.main()
