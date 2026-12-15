# SubTell

**A quiet, real-time conversation coach that floats above your video calls.**

SubTell notices when someone hesitates, such as a strained voice followed by a pause and a glance away, and shows a short tip like *"Pause and check in"*. After the call it gives you a plain-English summary and a follow-up message ready to send.

It works for interviews, team meetings, pitches and everyday calls. Video and audio are analyzed on your own machine.

## What it does

- **Live status in plain words:** *Calm & Clear*, *Slight Hesitation* or *High Tension*, with no scores to interpret.
- **Learns what is normal for each person:** it compares people to their own baseline, not to an average.
- **Two modes:** *Me (Solo)* uses your webcam and mic for practice. *Live Call* watches the call window and listens to the call audio.
- **Post-call summary:** an overall rating, a timeline of key moments and a follow-up message you can copy.
- **Optional cloud history:** save summaries to your own Supabase project, or leave it off.

## Architecture

```mermaid
flowchart LR
    subgraph device["Your computer"]
        direction LR
        subgraph capture["Capture"]
            V["Webcam or call window"]
            A["Mic or call audio"]
        end
        subgraph perception["On-device perception"]
            F["MediaPipe<br/>gaze, lips, brow,<br/>blinks, head freeze"]
            P["50 ms audio stream<br/>pauses, pitch, volume"]
            W["Whisper tiny.en<br/>speech to text"]
        end
        C["Calibrator<br/>personal baseline and<br/>1.5 s cue overlap"]
        G["LangGraph agent<br/>gate, then reason"]
        S["FastAPI server"]
        H["Electron + React HUD"]
        V --> F --> C
        A --> P --> C
        A --> W --> G
        C --> G --> S
        C --> S
        S <-->|"WebSocket + HTTP"| H
    end
    G <-->|"short text snippets only"| Q["Groq LLM"]
    S -.->|"optional summaries"| D[("Supabase")]
```

**How a tip happens**

1. Five times a second, the engine checks which voice and facial cues fired within the last 1.5 seconds. The friction score rises only when at least two independent cues overlap.
2. A local gate decides whether the moment is worth a closer look. It needs a high score, two or more independent cues, recent speech, and 30 seconds since the last tip.
3. Only then does the LLM read the last few seconds of text and decide whether to show a tip.

### Micro-expression pipeline

MediaPipe finds 478 points on the face and 52 blendshapes (how strongly each facial muscle movement shows) up to 15 times a second. Audio arrives in 50 ms chunks. Every reading carries a timestamp, so cues can be matched by when they happened.

| Cue | What it looks for | How it is measured |
|---|---|---|
| Pause | Going quiet mid-turn | 0.7–3.0 s since the exact end of speech |
| Lip press | Lips pressed together | Inner-lip gap, confirmed by the `mouthPress` blendshapes and by lips looking thinner than usual |
| Looking away | Eyes more than 15° from where the person usually looks | Iris position between the eye corners, averaged over both eyes |
| Brow pinch | Inner eyebrows drawn together | Gap between the inner brows divided by the distance between the eyes |
| Blink burst | Three or more blinks in 3 s | Eye Aspect Ratio compared with the person's own open eyes, plus the `eyeBlink` blendshapes |
| Micro-freeze | Head going still right after speech | Nose-tip speed compared with the person's usual speed while talking |
| Raised voice | Pitch that stays higher than usual | Median pitch over about 1 s |
| Trailing off | Voice fading more than usual at the end of a phrase | Volume across the last 1.0 s |
| Uptalk | A phrase ending on a rising tone | Slope of the pitch over the last 0.8 s, with the final 0.4 s also checked alone |

```mermaid
flowchart LR
    R["Timestamped<br/>readings"] --> Z["Compare with this<br/>person's baseline<br/>(first 9 s, then rolling)"]
    Z --> N["Ignore normal<br/>variation"]
    N --> K["Cue triggers<br/>(time, cue, strength)"]
    K --> T{"Two independent cues<br/>within 1.5 s?"}
    T -->|"yes, and a high score"| L["Ask the LLM"]
    T -->|no| Q["Stay calm"]
```

Two overlapping cues reach at most *Slight Hesitation*. *High Tension* always takes three. Cues that naturally go together count once: a head freeze with a pause, and uptalk with a raised voice.

**Limits:** SubTell does not know who asked a question, so "after a question" means right after someone was speaking. The cues were tuned on sample faces, synthetic voices and simulations, not on a labelled set of real conversations.

### Design choices worth a look

| Problem | Approach | Code |
|---|---|---|
| Quiet listening looks like hesitation | Only a 0.7–3.0 s gap right after speech counts as a pause, and the score fades during silence | [calibrator.py](engine/core/calibrator.py) |
| Pauses need exact timing, but a beep or a hum can pass for speech | An instant energy and zero-crossing check times every 50 ms chunk, then a small local voice model (Silero VAD) confirms it really is a voice | [audio.py](engine/sensors/audio.py) |
| Sitting still makes a blink look extreme | Minimum spread for each signal before comparing to the baseline | [calibrator.py](engine/core/calibrator.py) |
| Everyone's voice fades or rises at the end of a turn, then goes quiet | Those cues alone stay *Calm & Clear* until a facial cue or a raised voice joins in | [calibrator.py](engine/core/calibrator.py) |
| A resting mouth looks like pressed lips | Lip pressing needs closed lips **and** MediaPipe's `mouthPress` blendshapes | [vision.py](engine/sensors/vision.py) |
| A turned head distorts every distance on the face | It counts as one cue, looking away, and the other facial readings are skipped | [vision.py](engine/sensors/vision.py) |
| Open eyes measure differently from person to person | Blinks are judged against each person's own open eyes, not a fixed cut-off | [vision.py](engine/sensors/vision.py) |
| LLM calls are slow and cost money | Cheap local gate first, LLM only for likely moments | [agent.py](engine/core/agent.py) |
| Cloud services fail | Summaries fall back to local text, and storage errors never reach the user | [storage.py](engine/core/storage.py) |
| An overlay must not get in the way | A panel that stays above full-screen apps, takes clicks without stealing focus, and resizes to fit | [main.js](desktop/main.js) |

## Privacy

| Data | Where it goes |
|---|---|
| Video frames and audio | Processed in memory on your computer. Never saved, never uploaded. |
| Transcript | Created on your computer. Only the last few phrases are kept. |
| Short text snippets around a possible hesitation | Sent to Groq to write the tip and the post-call summary. |
| Post-call summaries | Kept in memory until you start a new call. Saved to **your** Supabase project only if you add keys. |

The signals are hints, not proof of what someone thinks or feels. Let people know when you use SubTell on a call, and follow your local rules on call monitoring.

## Quickstart (macOS)

You need **Python 3.12–3.14** (developed on 3.14; 3.15 is not supported yet by `onnxruntime`), **Node.js** and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Sandhya-scaler/SubTell.git
cd SubTell

# Engine
cd engine
python3.14 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env        # then paste your Groq key into .env
cd ..

# Desktop HUD
cd desktop && npm install && cd ..

./start.sh                  # Ctrl+C stops everything
```

The first start downloads two small models. macOS will ask for **Camera** and **Microphone** access, plus **Screen Recording** for Live Call mode.

### Live Call audio

SubTell hears the other person through a virtual audio device. It finds the device automatically and uses your default microphone if there isn't one.

- **macOS:** install [BlackHole 2ch](https://existential.audio/blackhole/). In *Audio MIDI Setup*, create a Multi-Output Device with BlackHole and your speakers, and choose it as your sound output so you can still hear the call.
- **Windows:** install [VB-CABLE](https://vb-audio.com/Cable/) and set *CABLE Input* as the call app's speaker, or turn on *Stereo Mix* if your sound card has it.

### Windows

Windows device detection is built in, but the full app has so far only been run on macOS. Set up the engine with `py -3.14 -m venv venv`, `venv\Scripts\pip install -r requirements.txt` and `copy .env.example .env`. Then use three terminals instead of `start.sh`:

```powershell
cd engine;  venv\Scripts\python server.py
cd desktop; npm run dev:ui
cd desktop; npm run dev:electron
```

### Optional: cloud history

1. Create a [Supabase](https://supabase.com) project and run [engine/supabase_schema.sql](engine/supabase_schema.sql) in its SQL Editor.
2. Add `SUPABASE_URL` and `SUPABASE_KEY` (the secret / `service_role` key) to `engine/.env`, then restart.

Opening the post-call summary now saves it, and `GET /history` returns recent calls. Without keys, SubTell works exactly the same, just without history.

## API

The engine listens on `127.0.0.1:8000`, so only your own computer can reach it.

| Endpoint | Purpose |
|---|---|
| `WS /ws` | Live status and tips, twice a second |
| `POST /mode/{solo\|call}` | Switch what is being observed |
| `POST /debrief` | Create the post-call summary (and save it if cloud history is on) |
| `GET /history?limit=20` | Saved summaries, newest first |
| `POST /reset` | Start a new call |
| `GET /health` | Engine status |

## Tests

```bash
cd engine && venv/bin/python -m unittest -v
```

They need no camera, microphone, internet or API key. They cover staying calm in silence, cue timing, the 1.5 s overlap rule and the agent's gate.

## Tech stack

**Engine:** Python, FastAPI, MediaPipe, OpenCV, librosa, faster-whisper (with Silero VAD), LangGraph, Groq, Supabase (optional)<br/>
**Desktop:** Electron, React, Vite
