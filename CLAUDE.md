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
cd engine && venv/bin/python -m unittest      # automated tests
cd desktop && npm start                       # HUD only
cd desktop && npx vite build                  # check that the UI compiles
```

Use Python 3.12–3.14 for `engine/venv`. On 3.15 the install fails because `onnxruntime` has no build for it.

`server.py` creates the engine on import, which opens the camera and loads Whisper, so stub `sensors.capture` and `sensors.transcriber` in `sys.modules` before importing it in a test.

Run the tests after any change to scoring or sensors. They use a virtual clock, so they need no hardware or API key. Synthetic tones are easier than real voices: check changes to voice cues with recorded or spoken sentences too.

## Layout

| Path | Role |
|---|---|
| `engine/server.py` | FastAPI app, worker threads, 0.2 s fusion loop, all endpoints |
| `engine/sensors/capture.py` | Webcam + mic (solo) or screen + loopback audio (call), as a 50 ms stream |
| `engine/sensors/vision.py` | MediaPipe landmarks + blendshapes: lip press, gaze, blinks, head speed, brow pinch |
| `engine/sensors/audio.py` | Speech start/end, pauses, pitch, volume drop, uptalk |
| `engine/sensors/transcriber.py` | faster-whisper, keeps only the last few phrases |
| `engine/core/calibrator.py` | Personal baseline, cue triggers, 1.5 s overlap fusion |
| `engine/core/agent.py` | LangGraph gate + Groq tip, post-call debrief |
| `engine/tests/` | Automated tests |
| `engine/core/storage.py` | Optional Supabase history |
| `engine/supabase_schema.sql` | `call_debriefs` table (RLS on, no public policies) |
| `desktop/main.js`, `preload.js` | Floating panel window, resize and clipboard bridge |
| `desktop/src/App.jsx` | The whole HUD |

## Things that are easy to break

**Fusion (`calibrator.py`)**
- Call `process` exactly once per fusion tick (0.2 s). It keeps the triggers, the baseline and the fading score.
- The score rises only when 2 or more independent cues fire within 1.5 s. `SAME_SIGNAL` lists pairs that count once (freeze with pause, uptalk with pitch).
- Pause, freeze, voice drop and uptalk are how everyone ends a turn. On their own they are capped at 55 (`TURN_ENDING_MAX`). Without the cap, ordinary talk showed "Slight Hesitation" 4–9% of the time.
- Any two cues must stay below 75, and a lip press with a pause must reach 62. Tests check both.
- A pause counts only 0.7–3.0 s after speech. After 3.0 s without speech all triggers are dropped and the score fades.
- Keep the minimum standard deviations (0.08 for facial cues, 18 Hz for pitch). Changes within one standard deviation score 0.
- `{}` as the vision reading means no face in view: facial cues score 0 and the baseline is left alone.

**Audio (`audio.py`, `capture.py`)**
- `MicrophoneStream` keeps one stream open. Nothing slow may run in `_audio_worker`: Whisper has its own thread and gets 2.0 s chunks.
- Energy and zero-crossing find the exact edges, then Silero confirms a voice. Energy alone took a hum for speech 83% of the time.
- Silence is 999 s until someone has spoken, so startup silence is not a pause.
- The pause clock is held while a new sound is first checked. Otherwise a 0.5 s breath reads as a 0.7 s pause.

**Facial cues (`vision.py`)**
- `FaceMetrics.analyze` is called exactly once per frame, in order. Speed, blinks and lips keep history.
- Landmarks are scaled 0–1 on both axes, so multiply x by the aspect ratio before comparing heights with widths.
- Closed lips alone are not a lip press: a relaxed closed mouth also has a gap of 0. The blendshapes must agree.
- Blinks compare EAR with the person's own open eyes. Open-eye EAR ranged from about 0.20 to 0.32 across sample faces.
- Past roughly 40° of head turn only `gaze_x` and `gaze_y` are returned, because all other distances are distorted.

**Thresholds**
- HUD labels (`App.jsx`): below 58 Calm & Clear, 58–74 Slight Hesitation, 75 and up High Tension.
- Tips (`server.py`): `friction_threshold=62`, 30 s cooldown.

**Engine**
- `face_landmarks` and `face_blendshapes` are lists of faces: use `[0]`.
- Run blocking calls (Groq, Supabase) off the event loop. The fusion loop never waits for Groq.
- `_start_fresh` replaces the calibrator. Work still running for an old call checks for that and drops its result.
- CORS allows only the HUD's origin (`localhost:5173`), because `/history` returns private summaries.

**HUD window (`main.js`)**
- Keep `type: "panel"`, `acceptFirstMouse` and the `"screen-saver"` level. They make the buttons clickable above full-screen apps on macOS.
- The window height follows the pill through `hud:resize`.

**`start.sh`**
- `set -m` gives each app its own process group, and `set +m` afterwards is what lets Ctrl+C reach the script. Keep both. It must run on macOS's Bash 3.2.
