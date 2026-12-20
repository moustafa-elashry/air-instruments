import cv2
import mediapipe as mp
import numpy as np
import pygame
import warnings
import sys
import math
import time

warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")

print("\n🔊 Initializing audio...")
try:
    pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(20)
    print("✅ Audio ready\n")
except Exception as e:
    print(f"❌ ERROR: {e}")
    sys.exit(1)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=1
)

def generate_tone(frequency, duration=3.0):
    """Generate sustained piano tone"""
    sample_rate = 22050
    n_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, n_samples, False)

    wave = 0.5 * np.sin(2 * np.pi * frequency * t)
    wave += 0.3 * np.sin(4 * np.pi * frequency * t)
    wave += 0.15 * np.sin(6 * np.pi * frequency * t)

    attack = int(0.05 * n_samples)
    envelope = np.ones_like(t)
    envelope[:attack] = np.linspace(0, 1, attack)

    wave = wave * envelope * 0.4
    wave = (wave * 32767).astype(np.int16)
    stereo_wave = np.column_stack((wave, wave))

    return pygame.sndarray.make_sound(stereo_wave)

# Generate notes with pitch variations
BASE_FREQUENCIES = {
    'C': 130.81,  # Do
    'D': 146.83,  # Re
    'E': 164.81,  # Mi
    'F': 174.61,  # Fa
    'G': 196.00,  # Sol
    'A': 220.00,  # La
    'B': 246.94,  # Si
}

print("🎵 Generating notes at multiple pitches (C2-C7)...")
sounds = {}
# Generate from octave 2 to 7 (5 octaves)
for note_name, base_freq in BASE_FREQUENCIES.items():
    for octave in range(2, 8):  # C2 to C7
        freq = base_freq * (2 ** (octave - 3))
        key = f"{note_name}{octave}"
        sounds[key] = generate_tone(freq)
        print(f"  Generated {key}: {freq:.2f} Hz")
print("✅ All notes generated\n")

# Improved finger bend detector using angles
class ImprovedFingerBendDetector:
    def __init__(self):
        self.finger_states = {}
        self.angle_threshold_bent = 140  # Degrees - finger is bent below this
        self.angle_threshold_straight = 160  # Degrees - finger is straight above this
        self.history_size = 5
        self.angle_history = {}

    def calculate_angle(self, p1, p2, p3):
        """Calculate angle at p2 between p1-p2-p3"""
        # Vectors
        v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
        v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

        # Angle in degrees
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))

        return angle

    def get_finger_angle(self, hand_landmarks, tip_id, pip_id, mcp_id):
        """Get angle at PIP joint (middle joint of finger)"""
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[pip_id]
        mcp = hand_landmarks.landmark[mcp_id]

        return self.calculate_angle(tip, pip, mcp)

    def update_finger(self, finger_id, angle):
        # Initialize history
        if finger_id not in self.angle_history:
            self.angle_history[finger_id] = []

        # Add to history
        self.angle_history[finger_id].append(angle)
        if len(self.angle_history[finger_id]) > self.history_size:
            self.angle_history[finger_id].pop(0)

        # Get smoothed angle
        smoothed_angle = np.mean(self.angle_history[finger_id])

        # Initialize state
        if finger_id not in self.finger_states:
            self.finger_states[finger_id] = {'bent': False}

        state = self.finger_states[finger_id]

        # State transitions with hysteresis
        if not state['bent']:
            if smoothed_angle < self.angle_threshold_bent:
                state['bent'] = True
                return 'press', smoothed_angle
        else:
            if smoothed_angle > self.angle_threshold_straight:
                state['bent'] = False
                return 'release', smoothed_angle

        return ('hold' if state['bent'] else None), smoothed_angle

bend_detector = ImprovedFingerBendDetector()

# Finger mapping with proper joint IDs
# Format: (note, solfege, tip_id, pip_id, mcp_id)
FINGER_MAPPING = {
    'Right_8': ('C', 'Do', 8, 6, 5),      # Right Index (tip, pip, mcp)
    'Right_12': ('D', 'Re', 12, 10, 9),   # Right Middle
    'Right_16': ('E', 'Mi', 16, 14, 13),  # Right Ring
    'Right_20': ('F', 'Fa', 20, 18, 17),  # Right Pinky
    'Left_8': ('G', 'Sol', 8, 6, 5),      # Left Index
    'Left_12': ('A', 'La', 12, 10, 9),    # Left Middle
    'Left_16': ('B', 'Si', 16, 14, 13),   # Left Ring
}

# Track active sounds
active_sounds = {}

def get_octave_from_y_position(y_pos):
    """
    Map Y position to octaves 2-7 (6 octaves)
    Top of screen = C7 (highest)
    Bottom of screen = C2 (lowest)
    """
    # Smooth mapping across full screen
    if y_pos < 0.15:
        return 7
    elif y_pos < 0.30:
        return 6
    elif y_pos < 0.45:
        return 5
    elif y_pos < 0.60:
        return 4
    elif y_pos < 0.75:
        return 3
    else:
        return 2

# Open camera
print("📷 Opening camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open camera")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
time.sleep(1)

ret, test_frame = cap.read()
if not ret:
    print("❌ Cannot read from camera")
    cap.release()
    sys.exit(1)

print("✅ Camera ready\n")

print("="*70)
print("🎹 IMPROVED PITCH-CONTROLLED PIANO 🎹")
print("="*70)
print("\n📋 HOW TO PLAY:")
print("  1. Show both hands (7 fingers: 4 right + 3 left)")
print("  2. BEND finger (curl it) to play note")
print("  3. RAISE hand UP = HIGHER pitch (up to C7)")
print("  4. LOWER hand DOWN = LOWER pitch (down to C2)")
print("  5. Uses ANGLE detection for accurate bend sensing")
print("\n🎼 FINGER MAPPING:")
print("  Right Hand: Index=Do(C), Middle=Re(D), Ring=Mi(E), Pinky=Fa(F)")
print("  Left Hand:  Index=Sol(G), Middle=La(A), Ring=Si(B)")
print("\n🎵 OCTAVE ZONES (Top to Bottom):")
print("  Zone 1 (0-15%):   Octave 7 (Highest)")
print("  Zone 2 (15-30%):  Octave 6")
print("  Zone 3 (30-45%):  Octave 5")
print("  Zone 4 (45-60%):  Octave 4")
print("  Zone 5 (60-75%):  Octave 3")
print("  Zone 6 (75-100%): Octave 2 (Lowest)")
print("\n⌨️  Press 'q' or ESC to quit\n")
print("="*70 + "\n")

cv2.namedWindow('Improved Pitch-Controlled Piano', cv2.WINDOW_NORMAL)
print("🎹 Piano is now running! Show your hands to the camera...")

# Colors for octave zones
OCTAVE_COLORS = {
    7: (255, 100, 100),  # Red tint
    6: (255, 180, 100),  # Orange
    5: (255, 255, 100),  # Yellow
    4: (100, 255, 100),  # Green
    3: (100, 255, 255),  # Cyan
    2: (100, 100, 255),  # Blue
}

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Draw octave zones with gradient
        zone_height = h // 6
        for octave in range(7, 1, -1):
            zone_idx = 7 - octave
            y_start = zone_idx * zone_height
            y_end = min((zone_idx + 1) * zone_height, h)

            color = OCTAVE_COLORS[octave]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, y_start), (w, y_end), color, -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            # Draw zone labels
            cv2.putText(frame, f"Octave {octave}", (10, y_start + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.line(frame, (0, y_end), (w, y_end), (255, 255, 255), 1)

        # Draw note labels at bottom
        note_names = ['Do(C)', 'Re(D)', 'Mi(E)', 'Fa(F)', 'Sol(G)', 'La(A)', 'Si(B)']
        label_width = w // 7
        for i, name in enumerate(note_names):
            x = i * label_width
            cv2.rectangle(frame, (x, h - 60), (x + label_width - 5, h), (255, 255, 255), -1)
            cv2.rectangle(frame, (x, h - 60), (x + label_width - 5, h), (0, 0, 0), 2)
            cv2.putText(frame, name, (x + 15, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Process hands
        current_fingers = set()

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label

                # Draw hand skeleton
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # Process each mapped finger
                for finger_key, (note_letter, solfege, tip_id, pip_id, mcp_id) in FINGER_MAPPING.items():
                    if not finger_key.startswith(hand_label):
                        continue

                    # Calculate angle at PIP joint
                    angle = bend_detector.get_finger_angle(hand_landmarks, tip_id, pip_id, mcp_id)

                    # Get positions
                    tip = hand_landmarks.landmark[tip_id]
                    pip = hand_landmarks.landmark[pip_id]
                    mcp = hand_landmarks.landmark[mcp_id]
                    tip_x, tip_y = int(tip.x * w), int(tip.y * h)
                    pip_x, pip_y = int(pip.x * w), int(pip.y * h)
                    mcp_x, mcp_y = int(mcp.x * w), int(mcp.y * h)

                    unique_id = f"{hand_label}_{tip_id}"
                    current_fingers.add(unique_id)

                    # Determine octave from Y position
                    current_octave = get_octave_from_y_position(tip.y)
                    current_note = f"{note_letter}{current_octave}"

                    # Visual feedback
                    is_bent = bend_detector.finger_states.get(unique_id, {}).get('bent', False)

                    # Draw finger joints
                    cv2.circle(frame, (mcp_x, mcp_y), 8, (255, 100, 0), -1)
                    cv2.circle(frame, (pip_x, pip_y), 8, (255, 200, 0), -1)

                    tip_color = (0, 0, 255) if is_bent else (0, 255, 0)
                    cv2.circle(frame, (tip_x, tip_y), 15, tip_color, -1)
                    cv2.circle(frame, (tip_x, tip_y), 15, (255, 255, 255), 3)

                    # Draw lines showing finger structure
                    line_color = (0, 0, 255) if is_bent else (0, 255, 0)
                    cv2.line(frame, (mcp_x, mcp_y), (pip_x, pip_y), line_color, 3)
                    cv2.line(frame, (pip_x, pip_y), (tip_x, tip_y), line_color, 3)

                    # Show note and angle info
                    note_display = f"{solfege}{current_octave}"
                    angle_display = f"{int(angle)}°"

                    cv2.putText(frame, note_display, (tip_x - 40, tip_y - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    cv2.putText(frame, angle_display, (tip_x - 30, tip_y + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    # Update finger state
                    action, smoothed_angle = bend_detector.update_finger(unique_id, angle)

                    if action == 'press':
                        channel = pygame.mixer.find_channel()
                        if channel and current_note in sounds:
                            channel.play(sounds[current_note], loops=-1)
                            active_sounds[unique_id] = {
                                'channel': channel,
                                'note': note_letter,
                                'octave': current_octave,
                                'solfege': solfege
                            }
                            print(f"🎵 {hand_label} {solfege}{current_octave} - ▶️ STARTED (angle: {int(smoothed_angle)}°)")

                    elif action == 'hold' and unique_id in active_sounds:
                        active = active_sounds[unique_id]
                        if active['octave'] != current_octave:
                            active['channel'].stop()
                            new_channel = pygame.mixer.find_channel()
                            if new_channel and current_note in sounds:
                                new_channel.play(sounds[current_note], loops=-1)
                                active_sounds[unique_id] = {
                                    'channel': new_channel,
                                    'note': note_letter,
                                    'octave': current_octave,
                                    'solfege': solfege
                                }
                                print(f"🎵 {hand_label} {solfege}: {current_octave} - 🔄 PITCH CHANGED")

                    elif action == 'release':
                        if unique_id in active_sounds:
                            active_sounds[unique_id]['channel'].stop()
                            note_info = active_sounds[unique_id]
                            del active_sounds[unique_id]
                            print(f"🎵 {hand_label} {note_info['solfege']}{note_info['octave']} - ⏹️ STOPPED (angle: {int(smoothed_angle)}°)")

            # Status bar
            cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
            status_text = f"Active: {len(active_sounds)} notes | BEND fingers to play | Height controls pitch (C2-C7)"
            cv2.putText(frame, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            # No hands
            if active_sounds:
                for sound_info in active_sounds.values():
                    sound_info['channel'].stop()
                active_sounds.clear()
                bend_detector.finger_states.clear()
                bend_detector.angle_history.clear()

            cv2.putText(frame, "SHOW YOUR HANDS", (w//2 - 200, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 4)

        # Clean disappeared fingers
        all_finger_ids = set(bend_detector.finger_states.keys())
        disappeared = all_finger_ids - current_fingers
        for finger_id in disappeared:
            if finger_id in active_sounds:
                active_sounds[finger_id]['channel'].stop()
                del active_sounds[finger_id]
            if finger_id in bend_detector.angle_history:
                del bend_detector.angle_history[finger_id]

        cv2.imshow('Improved Pitch-Controlled Piano', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n⌨️ Quit key pressed")
            break

except KeyboardInterrupt:
    print("\n⌨️ Interrupted by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    print("\n🧹 Cleaning up...")
    for sound_info in active_sounds.values():
        sound_info['channel'].stop()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pygame.mixer.quit()
    print("✅ Goodbye! 👋")