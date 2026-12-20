import pygame
import cv2
import mediapipe as mp
import numpy as np
import random
import time
import json
import os
import math
import sys
import warnings

# Suppress Pygame user warnings about fonts/pkgdata not being found
warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")
# ----------------------- Configuration -----------------------------------
FPS = 60
GAME_WIDTH, GAME_HEIGHT = 700, 900
WEBCAM_WIDTH, WEBCAM_HEIGHT = 640, 480
TOTAL_WIDTH = GAME_WIDTH + WEBCAM_WIDTH
COLUMNS = 7  # Do Re Mi Fa Sol La Si
TILE_HEIGHT = 120
TILE_GAP = 4
SAMPLE_RATE = 44100
SOUND_VOLUME = 0.4
HIGH_FILE = "highscore.json"
# Note names
NOTE_NAMES = ["Do", "Re", "Mi", "Fa", "Sol", "La", "Si"]
NOTE_COLORS = [
    (255, 100, 100),  # Do - Red
    (255, 180, 100),  # Re - Orange
    (255, 255, 100),  # Mi - Yellow
    (100, 255, 100),  # Fa - Green
    (100, 200, 255),  # Sol - Light Blue
    (150, 100, 255),  # La - Purple
    (255, 100, 200),  # Si - Pink
]
# Hit windows
HIT_WINDOWS = [(50, "Perfect"), (90, "Great"), (150, "Good"), (10000, "Miss")]
# Speed settings - REDUCED FOR SLOWER GAMEPLAY
GAME_SPEED = 180.0  # pixels per second (was 320.0)
# Real Songs - Format: (time_offset, column_index, duration_hint)
# Twinkle Twinkle Little Star: Do Do Sol Sol La La Sol - Fa Fa Mi Mi Re Re Do
SONGS = {
    "Twinkle Twinkle Little Star": [
        # Twinkle twinkle
        (0.0, 0), (0.7, 0), (1.4, 4), (2.1, 4), (2.8, 5), (3.5, 5), (4.2, 4),
        # little star
        (5.2, 3), (5.9, 3), (6.6, 2), (7.3, 2), (8.0, 1), (8.7, 1), (9.4, 0),
        # How I wonder
        (10.6, 4), (11.3, 4), (12.0, 3), (12.7, 3), (13.4, 2), (14.1, 2), (14.8, 1),
        # what you are
        (16.0, 4), (16.7, 4), (17.4, 3), (18.1, 3), (18.8, 2), (19.5, 2), (20.2, 1),
        # Up above the
        (21.4, 0), (22.1, 0), (22.8, 4), (23.5, 4), (24.2, 5), (24.9, 5), (25.6, 4),
        # world so high
        (26.8, 3), (27.5, 3), (28.2, 2), (28.9, 2), (29.6, 1), (30.3, 1), (31.0, 0),
    ],
    "Mary Had a Little Lamb": [
        # Mary had a little lamb
        (0.0, 2), (0.7, 1), (1.4, 0), (2.1, 1), (2.8, 2), (3.5, 2), (4.2, 2),
        # Little lamb, little lamb
        (5.4, 1), (6.1, 1), (6.8, 1), (8.2, 2), (8.9, 4), (9.6, 4),
        # Mary had a little lamb
        (11.0, 2), (11.7, 1), (12.4, 0), (13.1, 1), (13.8, 2), (14.5, 2), (15.2, 2),
        # Its fleece was white as snow
        (15.9, 2), (16.6, 1), (17.3, 1), (18.0, 2), (18.7, 1), (19.4, 0),
    ],
    "Happy Birthday": [
        # Happy birthday to you
        (0.0, 0), (0.7, 0), (1.4, 1), (2.1, 0), (2.8, 3), (4.2, 2),
        # Happy birthday to you
        (5.6, 0), (6.3, 0), (7.0, 1), (7.7, 0), (8.4, 4), (9.8, 3),
        # Happy birthday dear friend
        (11.2, 0), (11.9, 0), (12.6, 6), (13.3, 5), (14.0, 3), (14.7, 2), (15.4, 1),
        # Happy birthday to you
        (16.8, 6), (17.5, 6), (18.2, 5), (18.9, 3), (19.6, 4), (21.0, 3),
    ],
    "Jingle Bells": [
        # Jingle bells, jingle bells
        (0.0, 2), (0.7, 2), (1.4, 2), (2.8, 2), (3.5, 2), (4.2, 2),
        # Jingle all the way
        (5.6, 2), (6.3, 4), (7.0, 0), (7.7, 1), (8.4, 2),
        # Oh what fun it is to ride
        (11.2, 3), (11.9, 3), (12.6, 3), (13.3, 3), (14.0, 3), (14.7, 2), (15.4, 2),
        # In a one horse open sleigh
        (16.1, 2), (16.8, 1), (17.5, 1), (18.2, 2), (18.9, 1), (19.6, 0),
    ],
    "Ode to Joy": [
        # Mi Mi Fa Sol Sol Fa Mi Re
        (0.0, 2), (0.7, 2), (1.4, 3), (2.1, 4), (2.8, 4), (3.5, 3), (4.2, 2), (4.9, 1),
        # Do Do Re Mi Mi Re Re
        (5.6, 0), (6.3, 0), (7.0, 1), (7.7, 2), (8.4, 2), (9.1, 1), (9.8, 1),
        # Mi Mi Fa Sol Sol Fa Mi Re
        (11.2, 2), (11.9, 2), (12.6, 3), (13.3, 4), (14.0, 4), (14.7, 3), (15.4, 2), (16.1, 1),
        # Do Do Re Mi Re Do Do
        (16.8, 0), (17.5, 0), (18.2, 1), (18.9, 2), (19.6, 1), (20.3, 0), (21.0, 0),
    ],
}

# -------------------------------------------------------------------------
pygame.init()
pygame.mixer.init(frequency=SAMPLE_RATE)
screen = pygame.display.set_mode((TOTAL_WIDTH, GAME_HEIGHT))
pygame.display.set_caption("Hand Gesture Piano Tiles - Musical Edition")
clock = pygame.time.Clock()
# Fonts
FONT_L = pygame.font.SysFont("Arial", 40)
FONT_M = pygame.font.SysFont("Arial", 24)
FONT_S = pygame.font.SysFont("Arial", 18)
FONT_XS = pygame.font.SysFont("Arial", 14)
BIG_FONT = pygame.font.SysFont("Arial", 70)


# -------------------------------------------------------------------------
def load_json(file, default):
    try:
        if os.path.exists(file):
            with open(file, "r") as f:
                return json.load(f)
    except:
        pass
    return default


def save_json(file, obj):
    with open(file, "w") as f:
        json.dump(obj, f, indent=2)


# ----------------------- Sound Generation ---------------------------------
def make_piano_tone(note_index, octave=4, length_seconds=0.35):
    """Generate piano tone for Do Re Mi Fa Sol La Si"""
    try:
        # C major scale frequencies
        base_freqs = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88]  # C D E F G A B
        freq = base_freqs[note_index] * (2 ** (octave - 4))

        t = np.linspace(0, length_seconds, int(SAMPLE_RATE * length_seconds), False)

        # Piano-like harmonics
        wave = 0.5 * np.sin(2 * np.pi * freq * t)
        wave += 0.25 * np.sin(2 * np.pi * freq * 2 * t)
        wave += 0.15 * np.sin(2 * np.pi * freq * 3 * t)
        wave += 0.08 * np.sin(2 * np.pi * freq * 4 * t)

        # Envelope (attack-decay-sustain-release)
        attack = int(0.02 * len(t))
        decay = int(0.1 * len(t))
        release = int(0.2 * len(t))

        envelope = np.ones_like(t)
        envelope[:attack] = np.linspace(0, 1, attack)
        envelope[-release:] = np.linspace(1, 0, release)

        wave = wave * envelope * 0.6
        audio = (wave * (2 ** 15 - 1)).astype(np.int16)
        stereo = np.stack((audio, audio), axis=-1)

        sound = pygame.sndarray.make_sound(stereo)
        sound.set_volume(SOUND_VOLUME)
        return sound
    except Exception as e:
        print(f"Sound gen error: {e}")
        return None


def prepare_sounds():
    """Generate all 7 notes"""
    sounds = []
    print("🎵 Generating musical notes...")
    for i in range(COLUMNS):
        sound = make_piano_tone(i, octave=4)
        sounds.append(sound)
        print(f"  ✓ {NOTE_NAMES[i]} generated")
    print("✅ All notes ready!")
    return sounds


# --------------------------- Visual Helpers ------------------------------
def draw_text(surf, txt, font, color, pos):
    s = font.render(txt, True, color)
    surf.blit(s, pos)


def draw_centered(surf, txt, font, color, y, x_center=None):
    if x_center is None:
        x_center = GAME_WIDTH // 2
    s = font.render(txt, True, color)
    surf.blit(s, (x_center - s.get_width() // 2, y))


# --------------------------- Particles -----------------------------------
class Particle:
    def __init__(self, x, y, color):
        self.x = x + random.uniform(-12, 12)
        self.y = y + random.uniform(-8, 8)
        angle = random.uniform(-math.pi / 2 - 0.6, -math.pi / 2 + 0.6)
        speed = random.uniform(180, 420)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = random.uniform(0.45, 0.9)
        self.size = random.uniform(3, 7)
        self.color = color

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 900 * dt
        self.life -= dt

    def draw(self, surf):
        if self.life <= 0:
            return
        alpha = max(0, int(255 * (self.life / 0.9)))
        s = pygame.Surface((int(self.size * 2), int(self.size * 2)), pygame.SRCALPHA)
        pygame.draw.circle(s, (*self.color, alpha), (int(self.size), int(self.size)), int(self.size))
        surf.blit(s, (self.x - self.size, self.y - self.size))


# ----------------------------- Tile --------------------------------------
class Tile:
    def __init__(self, col, y, note_name=None, sequence_number=None):
        self.col = col
        self.width = GAME_WIDTH // COLUMNS
        self.x = col * self.width
        self.y = y
        self.h = TILE_HEIGHT
        self.hit = False
        self.alpha = 255
        self.note_name = note_name if note_name else NOTE_NAMES[col]
        self.color = NOTE_COLORS[col]
        self.sequence_number = sequence_number
        self.paused_at_line = False

    def rect(self):
        return pygame.Rect(
            self.x + TILE_GAP // 2,
            int(self.y) + TILE_GAP // 2,
            self.width - TILE_GAP,
            int(self.h) - TILE_GAP,
            )

    def update(self, dt, speed, game_frozen=False):
        if not self.hit:
            if not game_frozen:
                if self.y + self.h >= self.hit_line_y:
                    self.y = self.hit_line_y - self.h
                    self.paused_at_line = True
                else:
                    self.y += speed * dt
        else:
            self.y += speed * 0.25 * dt
            self.alpha = max(0, self.alpha - 500 * dt)

    @property
    def hit_line_y(self):
        return GAME_HEIGHT - 140

    def draw(self, surf):
        r = self.rect()

        if self.hit:
            color = self.color
        else:
            color = (40, 40, 45)

        s = pygame.Surface((r.w, r.h), pygame.SRCALPHA)
        s.fill((*color, int(self.alpha)))

        if not self.hit:
            note_surf = FONT_M.render(self.note_name, True, self.color)
            note_x = r.w // 2 - note_surf.get_width() // 2
            note_y = r.h // 2 - note_surf.get_height() // 2
            s.blit(note_surf, (note_x, note_y))

            if self.paused_at_line:
                pause_surf = FONT_XS.render("PLAY ME!", True, (255, 255, 100))
                pause_x = r.w // 2 - pause_surf.get_width() // 2
                s.blit(pause_surf, (pause_x, note_y + 30))

        surf.blit(s, (r.x, r.y))

        border_color = (*self.color, int(self.alpha)) if not self.hit else (255, 255, 255, int(self.alpha))
        pygame.draw.rect(surf, border_color, r, 2)


# ----------------------- Hand Tracking -----------------------------------
class FingerBendDetector:
    def __init__(self):
        self.finger_states = {}
        self.angle_threshold_bent = 130
        self.angle_threshold_straight = 160
        self.history_size = 3
        self.angle_history = {}

    def calculate_angle(self, p1, p2, p3):
        v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
        v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    def get_finger_angle(self, hand_landmarks, tip_id, pip_id, mcp_id):
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[pip_id]
        mcp = hand_landmarks.landmark[mcp_id]
        return self.calculate_angle(tip, pip, mcp)

    def update_finger(self, finger_id, angle):
        if finger_id not in self.angle_history:
            self.angle_history[finger_id] = []

        self.angle_history[finger_id].append(angle)
        if len(self.angle_history[finger_id]) > self.history_size:
            self.angle_history[finger_id].pop(0)

        smoothed_angle = np.mean(self.angle_history[finger_id])

        if finger_id not in self.finger_states:
            self.finger_states[finger_id] = {"bent": False}

        state = self.finger_states[finger_id]

        if not state["bent"]:
            if smoothed_angle < self.angle_threshold_bent:
                state["bent"] = True
                return "press"
        else:
            if smoothed_angle > self.angle_threshold_straight:
                state["bent"] = False
                return "release"

        return "hold" if state["bent"] else None


class HandController:
    def __init__(self):
        print("🎮 Initializing hand tracking...")
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )

        self.bend_detector = FingerBendDetector()

        # UPDATED FINGER MAPPING - Left to Right: Do Re Mi Fa Sol La Si
        # Left hand: Ring, Middle, Index
        # Right hand: Index, Middle, Ring, Pinky
        self.FINGER_MAPPING = {
            'Left_Ring': (0, 16, 14, 13),  # Do (column 0)
            'Left_Middle': (1, 12, 10, 9),  # Re (column 1)
            'Left_Index': (2, 8, 6, 5),  # Mi (column 2)
            'Right_Index': (3, 8, 6, 5),  # Fa (column 3)
            'Right_Middle': (4, 12, 10, 9),  # Sol (column 4)
            'Right_Ring': (5, 16, 14, 13),  # La (column 5)
            'Right_Pinky': (6, 20, 18, 17),  # Si (column 6)
        }

        self.finger_labels = {
            'Left_Ring': 'L-Ring',
            'Left_Middle': 'L-Middle',
            'Left_Index': 'L-Index',
            'Right_Index': 'R-Index',
            'Right_Middle': 'R-Middle',
            'Right_Ring': 'R-Ring',
            'Right_Pinky': 'R-Pinky',
        }

        print("✅ Hand tracking ready!")

    def process_frame(self, frame):
        """Process webcam frame and detect finger bends"""
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        finger_presses = []

        # Draw column indicators
        col_width = w // COLUMNS
        for i in range(COLUMNS):
            x_start = i * col_width
            x_end = (i + 1) * col_width
            color = NOTE_COLORS[i]

            # Column background
            overlay = frame.copy()
            cv2.rectangle(overlay, (x_start, 0), (x_end, h), color, -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            # Note name
            cv2.putText(frame, NOTE_NAMES[i], (x_start + col_width // 2 - 20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            # Column separator
            cv2.line(frame, (x_end, 0), (x_end, h), (255, 255, 255), 2)

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label

                # Draw hand skeleton
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )

                # Process each finger for this hand
                for finger_key, (col_idx, tip_id, pip_id, mcp_id) in self.FINGER_MAPPING.items():
                    if not finger_key.startswith(hand_label):
                        continue

                    angle = self.bend_detector.get_finger_angle(
                        hand_landmarks, tip_id, pip_id, mcp_id
                    )

                    tip = hand_landmarks.landmark[tip_id]
                    pip = hand_landmarks.landmark[pip_id]
                    mcp = hand_landmarks.landmark[mcp_id]
                    tip_x, tip_y = int(tip.x * w), int(tip.y * h)
                    pip_x, pip_y = int(pip.x * w), int(pip.y * h)
                    mcp_x, mcp_y = int(mcp.x * w), int(mcp.y * h)

                    finger_id = f"{hand_label}_{tip_id}"
                    action = self.bend_detector.update_finger(finger_id, angle)

                    is_bent = self.bend_detector.finger_states.get(finger_id, {}).get("bent", False)

                    # Draw finger joints and lines
                    joint_color = NOTE_COLORS[col_idx]
                    cv2.circle(frame, (mcp_x, mcp_y), 8, joint_color, -1)
                    cv2.circle(frame, (pip_x, pip_y), 8, joint_color, -1)

                    # Tip color changes when bent
                    tip_color = (0, 0, 255) if is_bent else (0, 255, 0)
                    cv2.circle(frame, (tip_x, tip_y), 15, tip_color, -1)
                    cv2.circle(frame, (tip_x, tip_y), 15, NOTE_COLORS[col_idx], 3)

                    # Draw finger lines
                    line_color = (0, 0, 255) if is_bent else (0, 255, 0)
                    cv2.line(frame, (mcp_x, mcp_y), (pip_x, pip_y), line_color, 3)
                    cv2.line(frame, (pip_x, pip_y), (tip_x, tip_y), line_color, 3)

                    # Label with note name
                    note_name = NOTE_NAMES[col_idx]
                    cv2.rectangle(frame, (tip_x - 25, tip_y - 35), (tip_x + 25, tip_y - 10), (0, 0, 0), -1)
                    cv2.putText(frame, note_name, (tip_x - 20, tip_y - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, NOTE_COLORS[col_idx], 2)

                    # Detect press
                    if action == "press":
                        finger_presses.append(col_idx)

        # Instructions - UPDATED
        cv2.rectangle(frame, (0, h - 100), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "LEFT HAND: Ring=Do | Middle=Re | Index=Mi", (10, h - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        cv2.putText(frame, "RIGHT HAND: Index=Fa | Middle=Sol | Ring=La | Pinky=Si", (10, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        cv2.putText(frame, "BEND finger to hit the note!", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return frame, finger_presses


# ------------------------- Game State ------------------------------------
class Game:
    def __init__(self):
        self.sounds = prepare_sounds()
        self.reset()

    def reset(self, keep_song=False):
        if not keep_song:
            self.song_name = list(SONGS.keys())[0]
            self.song = SONGS[self.song_name]

        self.tiles = []
        self.particles = []
        self.speed = GAME_SPEED

        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.running = True
        self.paused = False
        self.game_over = False
        self.hit_line_y = GAME_HEIGHT - 140
        self.total_hits = 0
        self.total_notes = len(self.song)
        self.missed_notes = 0

        self.high = load_json(HIGH_FILE, {"high": 0}).get("high", 0)

        # Song playback
        self.song_start_time = None
        self.song_index = 0
        self.song_completed = False

        # Track which note should be hit next
        self.next_note_to_hit = 0

    def select_song(self, song_name):
        if song_name in SONGS:
            self.song_name = song_name
            self.song = SONGS[song_name]
            self.total_notes = len(self.song)
            # Reset song playback state when selecting new song
            self.song_start_time = None
            self.song_index = 0
            self.next_note_to_hit = 0
            self.tiles = []
            self.particles = []

    def update(self, dt):
        if self.paused or self.game_over:
            for p in list(self.particles):
                p.update(dt)
                if p.life <= 0:
                    try:
                        self.particles.remove(p)
                    except:
                        pass
            return

        # Song-driven spawn
        now = time.time()
        if self.song_start_time is None:
            self.song_start_time = now

        # Spawn tiles based on song timing
        lead_time = (self.hit_line_y + TILE_HEIGHT) / self.speed

        # NEW: Only spawn next tile if previous note has been hit
        # Check if there's already a tile waiting to be hit
        has_waiting_tile = any(not t.hit and t.paused_at_line for t in self.tiles)

        if not has_waiting_tile:
            while self.song_index < len(self.song):
                event_time, col = self.song[self.song_index]
                spawn_time = self.song_start_time + event_time - lead_time

                if now >= spawn_time:
                    self.tiles.append(Tile(col, -TILE_HEIGHT, sequence_number=self.song_index))
                    self.song_index += 1
                    # Only spawn ONE tile at a time
                    break
                else:
                    break

        # Check if song is completed
        if self.song_index >= len(self.song) and len(self.tiles) == 0:
            self.song_completed = True
            self.game_over = True

        # Check if any tile is waiting at the hit line - freeze all tiles
        game_frozen = False
        for t in self.tiles:
            if not t.hit and t.paused_at_line:
                game_frozen = True
                break

        # Update tiles
        for t in list(self.tiles):
            t.update(dt, self.speed, game_frozen)

            # Remove only faded tiles after being hit
            if t.alpha <= 4:
                try:
                    self.tiles.remove(t)
                except:
                    pass

        # Update particles
        for p in list(self.particles):
            p.update(dt)
            if p.life <= 0:
                try:
                    self.particles.remove(p)
                except:
                    pass

    def draw(self, surf):
        # Background
        surf.fill((20, 20, 25))
        colw = GAME_WIDTH // COLUMNS

        # Draw column backgrounds
        for i in range(COLUMNS):
            r = pygame.Rect(i * colw, 0, colw, GAME_HEIGHT)
            color = (25, 25, 30) if i % 2 == 0 else (20, 20, 25)
            pygame.draw.rect(surf, color, r)

            # Column separator
            pygame.draw.line(surf, (60, 60, 70), (r.right, 0), (r.right, GAME_HEIGHT), 2)

            # Note name at top
            note_color = NOTE_COLORS[i]
            draw_text(surf, NOTE_NAMES[i], FONT_M, note_color, (r.x + colw // 2 - 20, 10))

        # Hit area
        pygame.draw.rect(surf, (50, 50, 55), (0, self.hit_line_y, GAME_WIDTH, GAME_HEIGHT - self.hit_line_y))
        pygame.draw.line(surf, (255, 255, 100), (0, self.hit_line_y), (GAME_WIDTH, self.hit_line_y), 5)

        # Tiles
        for t in sorted(self.tiles, key=lambda x: x.y):
            t.draw(surf)

        # Particles
        for p in self.particles:
            p.draw(surf)

        # HUD
        draw_text(surf, f"Score: {self.score}", FONT_M, (255, 255, 255), (12, 50))
        draw_text(surf, f"Combo: x{self.combo}", FONT_S, (255, 200, 100), (12, 85))
        draw_text(surf, f"Notes: {self.total_hits}/{self.total_notes}", FONT_S, (150, 255, 150), (12, 110))
        draw_text(surf, f"High: {self.high}", FONT_S, (200, 200, 200), (GAME_WIDTH - 120, 50))

        # Song name
        draw_text(surf, f"♪ {self.song_name}", FONT_M, (100, 200, 255), (12, GAME_HEIGHT - 30))

        if self.paused:
            s = pygame.Surface((GAME_WIDTH, GAME_HEIGHT), pygame.SRCALPHA)
            s.fill((8, 8, 8, 180))
            surf.blit(s, (0, 0))
            draw_centered(surf, "PAUSED", BIG_FONT, (255, 255, 255), GAME_HEIGHT // 2 - 60)
            draw_centered(surf, "Press ESC to continue", FONT_M, (200, 200, 200), GAME_HEIGHT // 2 + 20)

        if self.game_over:
            s = pygame.Surface((GAME_WIDTH, GAME_HEIGHT), pygame.SRCALPHA)
            s.fill((0, 0, 0, 200))
            surf.blit(s, (0, 0))

            if self.song_completed and self.missed_notes == 0:
                draw_centered(surf, "PERFECT!", BIG_FONT, (255, 215, 0), GAME_HEIGHT // 2 - 120)
                draw_centered(surf, "🌟 ALL NOTES HIT! 🌟", FONT_L, (255, 255, 100), GAME_HEIGHT // 2 - 50)
            else:
                draw_centered(surf, "GAME OVER", BIG_FONT, (255, 100, 100), GAME_HEIGHT // 2 - 120)

            draw_centered(surf, f"Score: {self.score}", FONT_L, (255, 255, 255), GAME_HEIGHT // 2)
            draw_centered(surf, f"Notes Hit: {self.total_hits}/{self.total_notes}", FONT_M, (200, 255, 200),
                          GAME_HEIGHT // 2 + 60)
            draw_centered(surf, "Press R to restart | M for menu", FONT_M, (220, 220, 220), GAME_HEIGHT // 2 + 100)

    def try_hit_by_col(self, col):
        """Only hit tiles in correct sequence order"""
        # Find unhit tiles in this column
        candidates = [t for t in self.tiles if t.col == col and not t.hit]
        if not candidates:
            return False

        # Sort by sequence number to find the correct tile
        candidates.sort(key=lambda t: t.sequence_number)

        # Get the tile that should be hit next
        correct_tile = None
        for t in candidates:
            if t.sequence_number == self.next_note_to_hit:
                correct_tile = t
                break

        # If no correct tile found, wrong note pressed
        if correct_tile is None:
            return False

        # Check if tile is at the hit line
        distance = abs((correct_tile.y + correct_tile.h) - self.hit_line_y)

        if distance <= HIT_WINDOWS[-1][0]:
            label = "Miss"
            for w, label_name in HIT_WINDOWS:
                if distance <= w:
                    label = label_name
                    break
            self.register_hit(correct_tile, label, distance)
            return True
        return False

    def register_hit(self, tile, label, distance):
        """Register a successful hit and play sound"""
        tile.hit = True
        self.total_hits += 1
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)

        # Increment next note to hit
        self.next_note_to_hit += 1

        # Score based on accuracy
        base_score = 100
        if label == "Perfect":
            base_score = 200
        elif label == "Great":
            base_score = 150
        elif label == "Good":
            base_score = 100

        self.score += base_score * max(1, self.combo // 5)

        cx = tile.x + tile.width // 2
        cy = tile.y + tile.h // 2

        # Particles with note color
        for _ in range(20):
            self.particles.append(Particle(cx, cy, tile.color))

        # Play sound when hitting a tile
        try:
            s = self.sounds[tile.col]
            if s:
                s.play()
        except:
            pass

    def register_miss(self, tile=None):
        """Miss - no longer used since tiles pause at line"""
        self.missed_notes += 1
        self.combo = 0
        self.game_over = True
        self.running = False

        # Save high score
        hs = load_json(HIGH_FILE, {"high": 0})
        if self.score > hs.get("high", 0):
            hs["high"] = self.score
            save_json(HIGH_FILE, hs)


# ----------------------------- Main --------------------------------------
def main():
    print("\n" + "=" * 70)
    print("🎹 HAND GESTURE PIANO TILES - MUSICAL EDITION")
    print("=" * 70)
    print("\n📹 Starting webcam...")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

    if not cap.isOpened():
        print("❌ Could not open webcam!")
        return

    print("✅ Webcam ready!")

    hand_controller = HandController()
    game = Game()

    running = True
    in_menu = True
    song_selection = 0
    song_list = list(SONGS.keys())

    print("\n" + "=" * 70)
    print("🎮 CONTROLS - 7 FINGERS FOR 7 NOTES (LEFT TO RIGHT):")
    print("  LEFT HAND:")
    print("    Ring   = Do  (Red)")
    print("    Middle = Re  (Orange)")
    print("    Index  = Mi  (Yellow)")
    print("  RIGHT HAND:")
    print("    Index  = Fa  (Green)")
    print("    Middle = Sol (Light Blue)")
    print("    Ring   = La  (Purple)")
    print("    Pinky  = Si  (Pink)")
    print("")
    print("  BEND each finger to hit its note!")
    print("  🎵 Notes must be played IN ORDER")
    print("  ⏸️  Tiles PAUSE at the line until you play them!")
    print("=" * 70 + "\n")

    while running:
        dt = clock.tick(FPS) / 1000.0

        # Read webcam
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Process hand tracking
        processed_frame, finger_presses = hand_controller.process_frame(frame)

        # Handle events
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN:
                if in_menu:
                    if ev.key == pygame.K_UP:
                        song_selection = (song_selection - 1) % len(song_list)
                        game.select_song(song_list[song_selection])
                    elif ev.key == pygame.K_DOWN:
                        song_selection = (song_selection + 1) % len(song_list)
                        game.select_song(song_list[song_selection])
                    elif ev.key == pygame.K_SPACE or ev.key == pygame.K_RETURN:
                        in_menu = False
                        game.reset(keep_song=True)  # Keep the selected song!
                else:
                    if ev.key == pygame.K_ESCAPE:
                        game.paused = not game.paused
                    elif ev.key == pygame.K_r:
                        game.reset()
                    elif ev.key == pygame.K_m:
                        in_menu = True
                        game.reset()
                    # Keyboard fallback for testing
                    elif not game.paused and not game.game_over:
                        key_map = {
                            pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3,
                            pygame.K_5: 4, pygame.K_6: 5, pygame.K_7: 6
                        }
                        if ev.key in key_map:
                            game.try_hit_by_col(key_map[ev.key])

        # Process finger presses only when active tile is present
        if not in_menu and not game.paused and not game.game_over:
            for col in finger_presses:
                game.try_hit_by_col(col)
        # Update game
        if not in_menu:
            game.update(dt)
        # Draw
        screen.fill((10, 10, 12))

        if in_menu:
            # Menu screen
            draw_centered(screen, "🎹 MUSICAL PIANO TILES 🎹", BIG_FONT, (100, 200, 255), 100)
            draw_centered(screen, "SELECT A SONG:", FONT_L, (255, 255, 255), 250)
            # Song list
            for i, song in enumerate(song_list):
                y_pos = 330 + i * 60
                if i == song_selection:
                    # Highlight selected
                    pygame.draw.rect(screen, (50, 100, 150),
                                     (GAME_WIDTH // 2 - 250, y_pos - 10, 500, 50),
                                     border_radius=10)
                    color = (255, 255, 100)
                    prefix = "♪♪ "
                else:
                    color = (200, 200, 200)
                    prefix = "   "

                draw_centered(screen, f"{prefix}{song}", FONT_M, color, y_pos)

            # Instructions - UPDATED
            draw_centered(screen, "↑↓ Select Song | SPACE/ENTER to Start", FONT_S, (150, 255, 150), 700)
            draw_centered(screen, "LEFT: Ring-Middle-Index = Do-Re-Mi", FONT_S, (255, 200, 100), 740)
            draw_centered(screen, "RIGHT: Index-Middle-Ring-Pinky = Fa-Sol-La-Si", FONT_S, (100, 200, 255), 770)
            draw_centered(screen, "🎵 Play notes IN ORDER - tiles wait for you!", FONT_S, (255, 255, 100), 810)
        else:
            game.draw(screen)

        # Draw webcam feed
        frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        frame_surface = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))
        screen.blit(frame_surface, (GAME_WIDTH, 0))

        # Webcam border
        pygame.draw.rect(screen, (100, 200, 255), (GAME_WIDTH, 0, WEBCAM_WIDTH, WEBCAM_HEIGHT), 4)

        pygame.display.flip()

    cap.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()