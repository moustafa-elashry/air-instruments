# Air Instruments 🎹🥁🎶

Play piano, flute and drums **in the air** with your webcam. No controller and no touch needed.
The app tracks both hands in real time with **MediaPipe Hands** (21 landmarks per hand) and turns
finger bends, finger positions and fast hand strikes into sound. The sound is synthesized live with NumPy.

## What it does

| Instrument | How you play it |
|---|---|
| **Piano** (`piano.py`) | Bend a finger to play a note: Do Re Mi Fa Sol La Si across both hands. It's a rhythm game with falling tiles, scoring (Perfect / Great / Good / Miss), combos, a high score and 5 built-in songs. |
| **Free piano** (`piano_free.py`) | The same finger-bend piano without the game: play anything you like, with sustained notes. |
| **Flute** (`flute.py`) | "Cover" holes by closing fingers, like real flute fingering (D4, F4, G4, A4, C5). It includes breath intensity and overblow control. |
| **Drums** (`drums.py`) | Strike quickly toward one of 7 virtual pads (Crash, Ride, Toms, Snare, Hi-Hat, Kick). Both hands work independently. |
| **Guitar** (`guitar.py`, experimental) | Strum by moving your hand up and down; the horizontal hand position bends the pitch. It isn't wired into the main menu yet. |

`main.py` puts the instruments in one window with an on-screen **NEXT** button to switch between them.

## How it works

1. **Capture:** OpenCV reads the webcam frame and mirrors it.
2. **Detect:** MediaPipe Hands finds up to 2 hands and returns 21 3D landmarks per hand.
3. **Understand gestures:** geometry on the landmarks (joint angles for finger bends, fingertip speed for
   drum hits, finger states for flute holes), with smoothing and cooldowns to avoid false triggers.
4. **Make sound:** tones and percussion are generated mathematically with NumPy (sine and harmonics,
   envelopes, filtered noise) and played with pygame / sounddevice at low latency.
5. **Draw:** OpenCV overlays keys, pads, tiles, particles and the score on the video.

## Run it

Use Python 3.9 to 3.12 (MediaPipe doesn't support newer versions yet), a webcam and speakers.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                   # all instruments
# or one instrument at a time:
python piano.py
python flute.py
python piano_free.py
```

Press **Q** or **Esc** to quit. On macOS, allow camera access for your terminal
(System Settings → Privacy & Security → Camera).

## Tech

Python · OpenCV · MediaPipe · NumPy · pygame · sounddevice

## Author

Moustafa Elashry, Computer Engineering, AASTMT
