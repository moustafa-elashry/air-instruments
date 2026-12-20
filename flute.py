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
import sounddevice as sd
from collections import deque

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")

# ----------------------- Configuration -----------------------------------
FPS = 60
GAME_WIDTH, GAME_HEIGHT = 700, 900
WEBCAM_WIDTH, WEBCAM_HEIGHT = 640, 480
TOTAL_WIDTH = GAME_WIDTH + WEBCAM_WIDTH
COLUMNS = 7  # 7 different fingerings for flute
TILE_HEIGHT = 120
TILE_GAP = 4
SAMPLE_RATE = 44100
SOUND_VOLUME = 0.4
HIGH_FILE = "flute_highscore.json"

# Flute note names and fingerings
NOTE_NAMES = ["D4", "F4", "G4", "A4", "C5", "E4", "F#4"]
NOTE_COLORS = [
    (255, 100, 100),  # D4 - Red
    (255, 180, 100),  # F4 - Orange
    (255, 255, 100),  # G4 - Yellow
    (100, 255, 100),  # A4 - Green
    (100, 200, 255),  # C5 - Light Blue
    (150, 100, 255),  # E4 - Purple
    (255, 100, 200),  # F#4 - Pink
]

# Fingering patterns (Index, Middle, Ring, Pinky)
FINGERINGS = [
    (False, False, False, False),  # D4 - all open
    (True, False, False, False),  # F4 - index only
    (True, True, False, False),  # G4 - index + middle
    (True, True, True, False),  # A4 - index + middle + ring
    (True, True, True, True),  # C5 - all covered
    (False, True, True, True),  # E4 - middle + ring + pinky
    (False, True, False, False),  # F#4 - middle only
]

# Note frequencies
NOTE_FREQUENCIES = {
    (False, False, False, False): 293.66,  # D4
    (True, False, False, False): 349.23,  # F4
    (True, True, False, False): 392.00,  # G4
    (True, True, True, False): 440.00,  # A4
    (True, True, True, True): 523.25,  # C5
    (False, True, True, True): 329.63,  # E4
    (False, True, False, False): 369.99,  # F#4
}

# Hit windows
HIT_WINDOWS = [(50, "Perfect"), (90, "Great"), (150, "Good"), (10000, "Miss")]

# Game speed - FASTER for more challenge
GAME_SPEED = 280.0  # pixels per second (increased from 180.0)

# Songs using note indices (0=D4, 1=F4, 2=G4, 3=A4, 4=C5, 5=E4, 6=F#4)
SONGS = {
    "Shape of You": [
        # Ed Sheeran - Simplified flute version
        (1.0, 0), (1.4, 1), (1.8, 2), (2.2, 3), (2.6, 2), (3.0, 1),
        (3.6, 0), (4.0, 1), (4.4, 2), (4.8, 3), (5.4, 2),
        (6.0, 3), (6.4, 3), (6.8, 2), (7.2, 1), (7.6, 2), (8.0, 3),
        (8.6, 2), (9.0, 1), (9.4, 0), (9.8, 1), (10.4, 2),
    ],
    "Let It Go": [
        # Frozen - Iconic melody
        (2.0, 0), (2.8, 1), (3.6, 2), (4.4, 3), (5.2, 4),
        (6.4, 4), (7.0, 3), (7.6, 2), (8.2, 1), (8.8, 0),
        (10.0, 2), (10.6, 3), (11.2, 4), (12.0, 3), (12.6, 2),
        (13.4, 3), (14.0, 2), (14.6, 1), (15.4, 0),
    ],
    "Believer": [
        # Imagine Dragons - Energetic rhythm
        (1.0, 3), (1.5, 3), (2.0, 3), (2.5, 2), (3.0, 1),
        (3.6, 3), (4.1, 3), (4.6, 3), (5.1, 2), (5.6, 1),
        (6.2, 4), (6.7, 3), (7.2, 2), (7.7, 1), (8.2, 0),
        (9.0, 3), (9.5, 3), (10.0, 4), (10.5, 3), (11.0, 2),
    ],
    "Someone Like You": [
        # Adele - Emotional ballad
        (2.0, 0), (3.0, 1), (4.0, 2), (5.0, 1), (6.0, 0),
        (7.5, 2), (8.5, 3), (9.5, 2), (10.5, 1),
        (12.0, 3), (13.0, 4), (14.0, 3), (15.0, 2), (16.0, 1),
        (17.5, 0), (18.5, 1), (19.5, 2), (20.5, 0),
    ],
    "Shallow": [
        # Lady Gaga & Bradley Cooper
        (1.5, 0), (2.5, 1), (3.5, 2), (4.5, 3),
        (5.5, 3), (6.5, 2), (7.5, 1), (8.5, 2),
        (9.5, 3), (10.5, 4), (11.5, 3), (12.5, 2),
        (13.5, 1), (14.5, 2), (15.5, 3), (16.5, 2), (17.5, 1), (18.5, 0),
    ],
    "Faded": [
        # Alan Walker - EDM melody
        (1.0, 2), (1.6, 3), (2.2, 4), (2.8, 3), (3.4, 2),
        (4.0, 3), (4.6, 2), (5.2, 1), (5.8, 2), (6.4, 3),
        (7.2, 4), (7.8, 3), (8.4, 2), (9.0, 3), (9.6, 4),
        (10.4, 3), (11.0, 2), (11.6, 1), (12.2, 0),
    ],
}

# -------------------------------------------------------------------------
pygame.init()
pygame.mixer.init(frequency=SAMPLE_RATE)
screen = pygame.display.set_mode((TOTAL_WIDTH, GAME_HEIGHT))
pygame.display.set_caption("Hand Flute Tiles - Musical Edition")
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


# ----------------------- Flute Sound Generation ---------------------------------
class FluteAudioGenerator:
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.block_size = 512
        self.current_frequency = 0.0
        self.target_frequency = 0.0
        self.phase = 0.0
        self.volume = 0.0
        self.target_volume = 0.0
        self.noise_level = 0.0
        self.target_noise_level = 0.0

        self.delay_buffer = deque(maxlen=int(self.sample_rate * 0.4))
        for _ in range(int(self.sample_rate * 0.4)):
            self.delay_buffer.append(0.0)
        self.delay_feedback = 0.4
        self.delay_mix = 0.4

        self.stream = None
        self.start_audio()

    def audio_callback(self, outdata, frames, time_info, status):
        output = np.zeros(frames, dtype=np.float32)

        for i in range(frames):
            self.volume += (self.target_volume - self.volume) * 0.03
            self.current_frequency += (self.target_frequency - self.current_frequency) * 0.1
            self.noise_level += (self.target_noise_level - self.noise_level) * 0.05

            sample = 0.0
            if self.volume > 0.005 and self.current_frequency > 20:
                self.phase += 2 * math.pi * self.current_frequency / self.sample_rate
                if self.phase > 2 * math.pi:
                    self.phase -= 2 * math.pi

                base_tone = math.sin(self.phase)
                harmonic3 = 0.05 * math.sin(3 * self.phase)
                harmonic5 = 0.02 * math.sin(5 * self.phase)
                noise = (np.random.rand() * 2 - 1) * self.noise_level

                raw_tone = (base_tone + harmonic3 + harmonic5) * self.volume * 0.5
                sample = raw_tone + noise * 0.1

            delay_sample = self.delay_buffer.popleft()
            output[i] = sample * (1 - self.delay_mix) + delay_sample * self.delay_mix
            self.delay_buffer.append(sample + delay_sample * self.delay_feedback)

        outdata[:, 0] = output

    def start_audio(self):
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.block_size,
                callback=self.audio_callback,
                dtype=np.float32
            )
            self.stream.start()
            print("✅ Flute audio ready!")
        except Exception as e:
            print(f"Audio error: {e}")

    def stop_audio(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def play_note(self, fingering, breath_intensity=0.8):
        """Play a flute note with given fingering"""
        freq = NOTE_FREQUENCIES.get(fingering, 293.66)
        self.target_frequency = freq
        self.target_volume = breath_intensity
        self.target_noise_level = breath_intensity * 0.1

    def stop_note(self):
        """Stop playing"""
        self.target_volume = 0.0
        self.target_noise_level = 0.0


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
        self.fingering = FINGERINGS[col]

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

            # Show fingering pattern
            finger_text = "".join(["●" if f else "○" for f in self.fingering])
            finger_surf = FONT_XS.render(finger_text, True, self.color)
            finger_x = r.w // 2 - finger_surf.get_width() // 2
            s.blit(finger_surf, (finger_x, note_y - 20))

            if self.paused_at_line:
                pause_surf = FONT_XS.render("PLAY ME!", True, (255, 255, 100))
                pause_x = r.w // 2 - pause_surf.get_width() // 2
                s.blit(pause_surf, (pause_x, note_y + 35))

        surf.blit(s, (r.x, r.y))

        border_color = (*self.color, int(self.alpha)) if not self.hit else (255, 255, 255, int(self.alpha))
        pygame.draw.rect(surf, border_color, r, 2)


# ----------------------- Hand Tracking -----------------------------------
class FluteHandController:
    def __init__(self):
        print("🎮 Initializing flute hand tracking...")
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )

        self.finger_states = [False] * 4
        self.breath_control = 0.0
        self.overblow_factor = 0.0

        self.finger_history = [[False] * 5 for _ in range(4)]
        self.finger_history_idx = 0

        print("✅ Flute hand tracking ready!")

    def calculate_finger_bend(self, landmarks, tip_idx, dip_idx, pip_idx, mcp_idx):
        """Detects if finger is bent"""
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        mcp = landmarks[mcp_idx]

        vertical_bend = tip.y > mcp.y + 0.05

        vec1_x = pip.x - mcp.x
        vec1_y = pip.y - mcp.y
        vec2_x = tip.x - pip.x
        vec2_y = tip.y - pip.y

        dot_product = vec1_x * vec2_x + vec1_y * vec2_y
        mag1 = math.sqrt(vec1_x ** 2 + vec1_y ** 2) + 0.001
        mag2 = math.sqrt(vec2_x ** 2 + vec2_y ** 2) + 0.001
        cos_angle = dot_product / (mag1 * mag2)

        is_bent_angle = cos_angle < 0.25
        return vertical_bend or is_bent_angle

    def smooth_finger_state(self, finger_idx, raw_state):
        """Smooth finger detection"""
        if finger_idx >= len(self.finger_history):
            return raw_state
        self.finger_history[finger_idx][self.finger_history_idx] = raw_state
        count = sum(self.finger_history[finger_idx])
        return count >= 3

    def process_frame(self, frame):
        """Process webcam frame and detect hand gestures"""
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        current_fingering = None
        breath_active = False

        # Draw column indicators
        col_width = w // COLUMNS
        for i in range(COLUMNS):
            x_start = i * col_width
            x_end = (i + 1) * col_width
            color = NOTE_COLORS[i]

            overlay = frame.copy()
            cv2.rectangle(overlay, (x_start, 0), (x_end, h), color, -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            cv2.putText(frame, NOTE_NAMES[i], (x_start + col_width // 2 - 20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.line(frame, (x_end, 0), (x_end, h), (255, 255, 255), 2)

        left_hand_lm = None
        right_hand_lm = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, hand_handedness in enumerate(results.multi_handedness):
                hand_label = hand_handedness.classification[0].label
                landmarks = results.multi_hand_landmarks[idx]

                if hand_label == 'Left':
                    left_hand_lm = landmarks
                    draw_color = (100, 255, 255)
                else:
                    right_hand_lm = landmarks
                    draw_color = (255, 150, 150)

                self.mp_draw.draw_landmarks(
                    frame, landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=draw_color, thickness=2, circle_radius=3),
                    self.mp_draw.DrawingSpec(color=(150, 150, 150), thickness=1)
                )

        # LEFT HAND: Fingering
        if left_hand_lm:
            lm = left_hand_lm.landmark
            finger_landmarks = [(8, 7, 6, 5), (12, 11, 10, 9), (16, 15, 14, 13), (20, 19, 18, 17)]
            raw_states = [self.calculate_finger_bend(lm, *fl) for fl in finger_landmarks]
            self.finger_states = [self.smooth_finger_state(i, raw_states[i]) for i in range(4)]
        else:
            self.finger_states = [False] * 4

        # RIGHT HAND: Breath control
        if right_hand_lm:
            lm = right_hand_lm.landmark
            dist = math.sqrt((lm[4].x - lm[8].x) ** 2 + (lm[4].y - lm[8].y) ** 2)
            self.breath_control = np.clip((dist - 0.05) / 0.15, 0.0, 1.0)
            breath_active = self.breath_control > 0.3
        else:
            self.breath_control = 0.0

        self.finger_history_idx = (self.finger_history_idx + 1) % 5

        # Determine current fingering
        current_fingering = tuple(self.finger_states)

        # Draw finger status - RIGHT HAND (Pinky to Index, left to right)
        # Reversed order: Pinky, Ring, Middle, Index
        finger_labels = ["Pinky", "Ring", "Middle", "Index"]
        finger_indices = [3, 2, 1, 0]  # Map display position to finger_states index
        base_x = w - 350  # Position on right side of screen
        for i in range(4):
            x_pos = base_x + i * 80
            y_pos = h - 120
            finger_idx = finger_indices[i]
            color = (0, 255, 0) if self.finger_states[finger_idx] else (100, 100, 100)
            cv2.circle(frame, (x_pos, y_pos), 25, color, -1)
            cv2.circle(frame, (x_pos, y_pos), 25, (255, 255, 255), 3)
            cv2.putText(frame, finger_labels[i][:3], (x_pos - 15, y_pos + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw breath meter
        cv2.rectangle(frame, (w - 100, h - 150), (w - 50, h - 50), (50, 50, 50), -1)
        breath_height = int(100 * self.breath_control)
        cv2.rectangle(frame, (w - 95, h - 50 - breath_height), (w - 55, h - 55),
                      (0, 255, 255), -1)
        cv2.rectangle(frame, (w - 100, h - 150), (w - 50, h - 50), (200, 200, 200), 2)
        cv2.putText(frame, "BREATH", (w - 110, h - 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Instructions - Updated with correct order
        cv2.rectangle(frame, (0, h - 50), (w - 120, h), (0, 0, 0), -1)
        cv2.putText(frame, "LEFT HAND (Notes): Pinky-Ring-Middle-Index --> See indicators on RIGHT", (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        cv2.putText(frame, "RIGHT HAND (Breath): Thumb-Index distance = Breath control", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)

        return frame, current_fingering, breath_active


# ------------------------- Game State ------------------------------------
class Game:
    def __init__(self, audio_gen):
        self.audio_gen = audio_gen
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

        self.song_start_time = None
        self.song_index = 0
        self.song_completed = False
        self.next_note_to_hit = 0

    def select_song(self, song_name):
        if song_name in SONGS:
            self.song_name = song_name
            self.song = SONGS[song_name]
            self.total_notes = len(self.song)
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

        now = time.time()
        if self.song_start_time is None:
            self.song_start_time = now

        lead_time = (self.hit_line_y + TILE_HEIGHT) / self.speed
        has_waiting_tile = any(not t.hit and t.paused_at_line for t in self.tiles)

        if not has_waiting_tile:
            while self.song_index < len(self.song):
                event_time, col = self.song[self.song_index]
                spawn_time = self.song_start_time + event_time - lead_time

                if now >= spawn_time:
                    self.tiles.append(Tile(col, -TILE_HEIGHT, sequence_number=self.song_index))
                    self.song_index += 1
                    break
                else:
                    break

        if self.song_index >= len(self.song) and len(self.tiles) == 0:
            self.song_completed = True
            self.game_over = True

        game_frozen = False
        for t in self.tiles:
            if not t.hit and t.paused_at_line:
                game_frozen = True
                break

        for t in list(self.tiles):
            t.update(dt, self.speed, game_frozen)
            if t.alpha <= 4:
                try:
                    self.tiles.remove(t)
                except:
                    pass

        for p in list(self.particles):
            p.update(dt)
            if p.life <= 0:
                try:
                    self.particles.remove(p)
                except:
                    pass

    def draw(self, surf):
        surf.fill((20, 20, 25))
        colw = GAME_WIDTH // COLUMNS

        for i in range(COLUMNS):
            r = pygame.Rect(i * colw, 0, colw, GAME_HEIGHT)
            color = (25, 25, 30) if i % 2 == 0 else (20, 20, 25)
            pygame.draw.rect(surf, color, r)
            pygame.draw.line(surf, (60, 60, 70), (r.right, 0), (r.right, GAME_HEIGHT), 2)
            note_color = NOTE_COLORS[i]
            draw_text(surf, NOTE_NAMES[i], FONT_M, note_color, (r.x + colw // 2 - 25, 10))

        pygame.draw.rect(surf, (50, 50, 55), (0, self.hit_line_y, GAME_WIDTH, GAME_HEIGHT - self.hit_line_y))
        pygame.draw.line(surf, (255, 255, 100), (0, self.hit_line_y), (GAME_WIDTH, self.hit_line_y), 5)

        for t in sorted(self.tiles, key=lambda x: x.y):
            t.draw(surf)

        for p in self.particles:
            p.draw(surf)

        draw_text(surf, f"Score: {self.score}", FONT_M, (255, 255, 255), (12, 50))
        draw_text(surf, f"Combo: x{self.combo}", FONT_S, (255, 200, 100), (12, 85))
        draw_text(surf, f"Notes: {self.total_hits}/{self.total_notes}", FONT_S, (150, 255, 150), (12, 110))
        draw_text(surf, f"High: {self.high}", FONT_S, (200, 200, 200), (GAME_WIDTH - 120, 50))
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
                draw_centered(surf, "SONG COMPLETE", BIG_FONT, (100, 255, 100), GAME_HEIGHT // 2 - 120)

            draw_centered(surf, f"Score: {self.score}", FONT_L, (255, 255, 255), GAME_HEIGHT // 2)
            draw_centered(surf, f"Notes Hit: {self.total_hits}/{self.total_notes}", FONT_M, (200, 255, 200),
                          GAME_HEIGHT // 2 + 60)
            draw_centered(surf, "Press R to restart | M for menu", FONT_M, (220, 220, 220), GAME_HEIGHT // 2 + 100)

    def try_hit(self, fingering, breath_active):
        """Try to hit a tile with current fingering and breath"""
        if not breath_active:
            return False

        # Find which column this fingering corresponds to
        try:
            col = FINGERINGS.index(fingering)
        except ValueError:
            return False

        candidates = [t for t in self.tiles if t.col == col and not t.hit]
        if not candidates:
            return False

        candidates.sort(key=lambda t: t.sequence_number)

        correct_tile = None
        for t in candidates:
            if t.sequence_number == self.next_note_to_hit:
                correct_tile = t
                break

        if correct_tile is None:
            return False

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
        """Register a hit"""
        tile.hit = True
        self.total_hits += 1
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.next_note_to_hit += 1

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

        for _ in range(20):
            self.particles.append(Particle(cx, cy, tile.color))

        # Play flute sound
        self.audio_gen.play_note(tile.fingering, breath_intensity=0.8)

        # Save high score
        if self.score > self.high:
            self.high = self.score
            save_json(HIGH_FILE, {"high": self.score})


# ----------------------------- Main --------------------------------------
def main():
    print("\n" + "=" * 70)
    print("🎵 HAND FLUTE TILES - MUSICAL EDITION")
    print("=" * 70)
    print("\n📹 Starting webcam...")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

    if not cap.isOpened():
        print("❌ Could not open webcam!")
        return

    print("✅ Webcam ready!")

    audio_gen = FluteAudioGenerator()
    hand_controller = FluteHandController()
    game = Game(audio_gen)

    running = True
    in_menu = True
    song_selection = 0
    song_list = list(SONGS.keys())

    last_fingering = None
    last_breath = False

    print("\n" + "=" * 70)
    print("🎮 CONTROLS:")
    print("  LEFT HAND: Curl fingers to change notes")
    print("    ○○○○ = D4 (all open)")
    print("    ●○○○ = F4 (index)")
    print("    ●●○○ = G4 (index+middle)")
    print("    ●●●○ = A4 (index+middle+ring)")
    print("    ●●●● = C5 (all covered)")
    print("  RIGHT HAND: Thumb-Index distance = Breath")
    print("  🎵 Play notes IN ORDER - tiles pause and wait!")
    print("=" * 70 + "\n")

    while running:
        dt = clock.tick(FPS) / 1000.0

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        processed_frame, current_fingering, breath_active = hand_controller.process_frame(frame)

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
                        game.reset(keep_song=True)
                else:
                    if ev.key == pygame.K_ESCAPE:
                        game.paused = not game.paused
                    elif ev.key == pygame.K_r:
                        game.reset()
                    elif ev.key == pygame.K_m:
                        in_menu = True
                        game.reset()

        # Detect note playing (fingering change + breath)
        if not in_menu and not game.paused and not game.game_over:
            if current_fingering and breath_active:
                # Only trigger on new fingering or new breath
                if current_fingering != last_fingering or (breath_active and not last_breath):
                    game.try_hit(current_fingering, breath_active)

            # Stop sound when breath stops
            if not breath_active and last_breath:
                audio_gen.stop_note()

            last_fingering = current_fingering
            last_breath = breath_active

        if not in_menu:
            game.update(dt)

        screen.fill((10, 10, 12))

        if in_menu:
            draw_centered(screen, "🎵 FLUTE TILES 🎵", BIG_FONT, (100, 200, 255), 100)
            draw_centered(screen, "SELECT A SONG:", FONT_L, (255, 255, 255), 250)

            for i, song in enumerate(song_list):
                y_pos = 330 + i * 60
                if i == song_selection:
                    pygame.draw.rect(screen, (50, 100, 150),
                                     (GAME_WIDTH // 2 - 250, y_pos - 10, 500, 50),
                                     border_radius=10)
                    color = (255, 255, 100)
                    prefix = "♪♪ "
                else:
                    color = (200, 200, 200)
                    prefix = "   "

                draw_centered(screen, f"{prefix}{song}", FONT_M, color, y_pos)

            draw_centered(screen, "↑↓ Select | SPACE/ENTER to Start", FONT_S, (150, 255, 150), 700)
            draw_centered(screen, "LEFT: Pinky-Ring-Middle-Index | RIGHT: Breath", FONT_S, (255, 200, 100), 740)
            draw_centered(screen, "🎵 Play notes IN ORDER - tiles wait for you!", FONT_S, (255, 255, 100), 780)
        else:
            game.draw(screen)

        frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        frame_surface = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))
        screen.blit(frame_surface, (GAME_WIDTH, 0))

        pygame.draw.rect(screen, (100, 200, 255), (GAME_WIDTH, 0, WEBCAM_WIDTH, WEBCAM_HEIGHT), 4)

        pygame.display.flip()

    audio_gen.stop_audio()
    cap.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()