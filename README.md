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
            P["Silero VAD + librosa<br/>pitch, pauses"]
            W["Whisper tiny.en<br/>speech to text"]
        end
        C["Calibrator<br/>personal baseline and<br/>friction score"]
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

1. Every half second, the engine combines voice and facial cues into one friction score.
2. A local gate decides whether the moment is worth a closer look. It needs a high score, at least two independent signals at once, recent speech, and 30 seconds since the last tip.
3. Only then does the LLM read the last few seconds of text and decide whether to show a tip.

### Micro-expression pipeline

MediaPipe finds 478 points on the face up to 10 times a second. Five small geometric measurements turn them into cues, with no emotion-recognition model involved:

| Cue | What it looks for | How it is measured |
|---|---|---|
| Gaze away | Looking off to the side | Iris position between the corners of the eye |
| Lip tension | Lips pressed shut | Mouth opening divided by mouth width |
| Micro-freeze | Head suddenly very still | Nose movement between frames, averaged over about 1 s |
| Brow pinch | Inner eyebrows drawn together | Gap between the inner brows (points 107 and 336) divided by the distance between the outer eye corners (33 and 263) |
| Blink burst | Several quick blinks | Eye Aspect Ratio compared with the person's own open eyes. Three or more blinks in 3 s counts as a burst. |

Each cue then goes through the same steps:

```mermaid
flowchart LR
    L["Face points"] --> M["5 cues<br/>0 to 1"]
    M --> Z["Compare with this<br/>person's last minute"]
    Z --> N["Ignore changes within<br/>normal variation"]
    N --> K["Add to pause and pitch"]
    K --> T{"Two or more<br/>independent cues?"}
    T -->|"yes, and a high score"| R["Ask the LLM"]
    T -->|no| Q["Stay quiet"]
```

Pause (35 points) and voice pitch (30) weigh the most, followed by gaze (20), brow pinch (15), lip tension (15), micro-freeze (10) and blink burst (10). The total is capped at 100. No single cue can reach *Slight Hesitation* (58) by itself.

Facial cues only count during speech or in the 3 seconds after it. SubTell does not know who asked a question, so a blink burst "after a question" means a burst right after someone was speaking. At 10 frames a second, some very fast blinks are missed.

### Design choices worth a look

| Problem | Approach | Code |
|---|---|---|
| Quiet listening looks like hesitation | Only a 0.7–3.5 s gap right after speech counts as a pause, and the score fades during silence | [calibrator.py](engine/core/calibrator.py) |
| Typing or a closing door sounds like someone talking, then stopping | A small local voice detector (Silero VAD) decides what counts as speech, not volume | [audio.py](engine/sensors/audio.py) |
| Sitting still makes a blink look extreme | Minimum spread for each signal before comparing to the baseline | [calibrator.py](engine/core/calibrator.py) |
| Finishing a sentence closes the mouth and stills the head | Lip tension and head freeze count as one signal, not two | [calibrator.py](engine/core/calibrator.py), [agent.py](engine/core/agent.py) |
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

## Tech stack

**Engine:** Python, FastAPI, MediaPipe, OpenCV, librosa, faster-whisper (with Silero VAD), LangGraph, Groq, Supabase (optional)<br/>
**Desktop:** Electron, React, Vite
