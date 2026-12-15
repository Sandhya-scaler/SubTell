# SubTell

Real-time conversation coach: a local Python engine reads face and voice signals, and an Electron + React pill (the HUD) shows a plain-English status, live tips and a post-call summary.

## Rules

- **Never include Co-Authored-By trailers in git commits.**
- Never commit secrets. Real keys live only in `engine/.env`; `engine/.env.example` holds placeholders. The GitHub repo is public.
- User-facing text is plain English: no scores, percentages or jargon in the HUD.
- Coaching stays general (interviews, meetings, pitches, everyday calls). Don't hardcode sales or pricing.
- The app must keep working with no Supabase keys and when Groq is unreachable.

## Commands

```bash
./start.sh                                    # engine + HUD, Ctrl+C stops both
cd engine && venv/bin/python server.py        # engine only (opens camera and mic)
cd engine && venv/bin/pip install -r requirements.txt
cd desktop && npm start                       # HUD only
cd desktop && npx vite build                  # check that the UI compiles
```

Use Python 3.12–3.14 for `engine/venv`. On 3.15 the install fails because `onnxruntime` has no build for it.

There is no automated test suite. `server.py` creates the engine on import, which opens the camera and loads Whisper, so stub `sensors.*` in `sys.modules` before importing it in a test.

## Layout

| Path | Role |
|---|---|
| `engine/server.py` | FastAPI app, worker threads, 0.5 s fusion loop, all endpoints |
| `engine/sensors/capture.py` | Webcam + mic (solo) or screen + loopback audio (call) |
| `engine/sensors/vision.py` | MediaPipe FaceLandmarker: gaze, lip tension, head freeze, brow pinch, blink burst |
| `engine/sensors/audio.py` | Speech detection, pitch, seconds since last speech |
| `engine/sensors/transcriber.py` | faster-whisper, keeps only the last few phrases |
| `engine/core/calibrator.py` | Personal baseline and friction score |
| `engine/core/agent.py` | LangGraph gate + Groq tip, post-call debrief |
| `engine/core/storage.py` | Optional Supabase history |
| `engine/supabase_schema.sql` | `call_debriefs` table (RLS on, no public policies) |
| `desktop/main.js`, `preload.js` | Floating panel window, resize and clipboard bridge |
| `desktop/src/App.jsx` | The whole HUD |

## Things that are easy to break

**Scoring (`calibrator.py`)**
- A pause counts only 0.7–3.5 s after speech. Beyond 3.5 s the person is listening, so `pause_spike` is 0.
- After 3 s without speech the score decays by 40% per call. Call `get_spike_scores` exactly once per fusion tick.
- The last spoken pitch is carried into the pause that follows. Without it the score tops out at 70 and "High Tension" can never appear.
- Keep the minimum standard deviations (0.08 for every facial cue, 18 Hz for pitch).
- Changes within one standard deviation score 0 (`Z_NORMAL`). Without this, small wobbles add up to false alarms in ordinary pauses.
- Lip tension and head freeze both rise whenever someone stops talking. Only the stronger one is added to the score, and `count_active_signals` in `agent.py` counts them as one.
- Keep every single weight below 58, so one cue alone never changes the label.
- An empty face dict means no face in view: facial cues score 0 and the baseline is left alone.
- Speech means a voice was detected (Silero VAD), not just volume. Otherwise typing followed by quiet scores like a pause.
- `audio.py` reports a gap of 999 s until someone has spoken, so startup silence is not a pause.

**Facial cues (`vision.py`)**
- Call `VisionSensor.analyze` exactly once per frame. Freeze and blinks keep history between frames.
- Blinks compare EAR with the person's own open-eye level. Don't switch to a fixed cut-off: open-eye EAR ranged from about 0.20 to 0.32 across sample faces.
- Call `reset()` when the observed person changes.

**Thresholds**
- HUD labels (`App.jsx`): below 58 Calm & Clear, 58–74 Slight Hesitation, 75 and up High Tension.
- Tips (`server.py`): `friction_threshold=62`, 30 s cooldown.

**Engine**
- `results.face_landmarks` is a list of faces: use `[0]`.
- Run blocking calls (Groq, Supabase) off the event loop.
- CORS allows only the HUD's origin (`localhost:5173`), because `/history` returns private summaries.

**HUD window (`main.js`)**
- Keep `type: "panel"`, `acceptFirstMouse` and the `"screen-saver"` level. They make the buttons clickable above full-screen apps on macOS.
- The window height follows the pill through `hud:resize`.

**`start.sh`**
- `set -m` gives each app its own process group, and `set +m` afterwards is what lets Ctrl+C reach the script. Keep both. It must run on macOS's Bash 3.2.
