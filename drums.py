import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import warnings

# Suppress pygame warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")


class DrumsInstrument:
    """Improved drums instrument with better sound and performance"""

    def __init__(self):
        print("🥁 Initializing Drums...")

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            model_complexity=1
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Initialize pygame mixer with lower latency
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(32)  # More channels for better polyphony
        except:
            print("⚠️ Audio already initialized")

        # Generate drum sounds with INCREASED VOLUME
        self.drum_sounds = self._generate_drum_sounds()

        # Define drum pads with better layout
        self.drum_pads = self._create_drum_pads()

        # Hand tracking
        self.drum_trackers = {
            'Right': DrumStickTracker('Right'),
            'Left': DrumStickTracker('Left')
        }

        print("✅ Drums ready")

    def _generate_drum_sounds(self):
        """Generate drum sounds with INCREASED VOLUME"""
        print("  Generating drum sounds...")

        sounds = {
            # INCREASED AMPLITUDE: 0.7-0.9 instead of 0.3-0.5
            'SNARE': self._generate_percussion_hit(200, 250, 0.6, amplitude=0.85),
            'KICK': self._generate_percussion_hit(60, 350, 0.9, amplitude=0.95),
            'TOM_HIGH': self._generate_percussion_hit(150, 250, 0.7, amplitude=0.80),
            'TOM_MID': self._generate_percussion_hit(100, 300, 0.8, amplitude=0.85),
            'CYMBAL': self._generate_noise_cymbal(600, amplitude=0.75),
            'HI_HAT': self._generate_noise_cymbal(150, amplitude=0.70),
        }

        print("  ✓ All drum sounds generated")
        return sounds

    def _generate_percussion_hit(self, freq, duration_ms, envelope_curve, amplitude=0.8):
        """Generate percussion with adjustable amplitude"""
        sample_rate = 44100
        duration_s = duration_ms / 1000.0
        n_samples = int(sample_rate * duration_s)
        t = np.linspace(0, duration_s, n_samples, False)

        # Base sine wave with harmonics for richer sound
        wave = np.sin(2 * np.pi * freq * t)
        wave += 0.3 * np.sin(2 * np.pi * freq * 2 * t)  # 2nd harmonic
        wave += 0.15 * np.sin(2 * np.pi * freq * 3 * t)  # 3rd harmonic

        # Sharp decay envelope
        attack_samples = int(0.01 * n_samples)
        decay = np.exp(-t * (1.0 / (duration_s * envelope_curve)))

        envelope = decay
        envelope[:attack_samples] = np.linspace(0, envelope[attack_samples], attack_samples)

        # Apply envelope and INCREASED amplitude
        wave = wave * envelope * amplitude
        wave = np.clip(wave, -1.0, 1.0)  # Prevent clipping
        wave = (wave * 32767).astype(np.int16)
        stereo_wave = np.column_stack((wave, wave))

        return pygame.sndarray.make_sound(stereo_wave)

    def _generate_noise_cymbal(self, duration_ms, amplitude=0.7):
        """Generate cymbal sound with adjustable amplitude"""
        sample_rate = 44100
        duration_s = duration_ms / 1000.0
        n_samples = int(sample_rate * duration_s)

        # White noise with high-pass filter for more realistic cymbal
        noise = np.random.normal(0, 1, n_samples)

        # Simple high-pass: emphasize high frequencies
        for i in range(1, len(noise)):
            noise[i] = noise[i] + 0.5 * noise[i-1]

        # Sharp decay envelope
        t = np.linspace(0, duration_s, n_samples, False)
        decay = np.exp(-t * (1.0 / (duration_s * 0.15)))

        wave = noise * decay * amplitude
        wave = np.clip(wave, -1.0, 1.0)
        wave = (wave * 32767).astype(np.int16)
        stereo_wave = np.column_stack((wave, wave))

        return pygame.sndarray.make_sound(stereo_wave)

    def _create_drum_pads(self):
        """Create drum pad layout"""
        # Using relative coordinates (0-1000)
        return [
            DrumPad('CRASH', (180, 150, 120, 120), 'CYMBAL', (255, 100, 50)),
            DrumPad('RIDE', (820, 150, 120, 120), 'CYMBAL', (100, 255, 50)),
            DrumPad('TOM 1', (300, 350, 90, 90), 'TOM_HIGH', (50, 150, 255)),
            DrumPad('SNARE', (500, 500, 150, 150), 'SNARE', (255, 50, 50)),
            DrumPad('TOM 2', (700, 350, 90, 90), 'TOM_MID', (150, 50, 255)),
            DrumPad('HI-HAT', (180, 500, 80, 80), 'HI_HAT', (255, 255, 0)),
            DrumPad('KICK', (500, 800, 200, 150), 'KICK', (50, 50, 255)),
        ]

    def process_frame(self, frame):
        """Process frame for drums"""
        h, w = frame.shape[:2]
        current_time = time.time()

        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        # Draw drum pads
        for pad in self.drum_pads:
            pad.draw(frame, h, w)

        # Process hands
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                hand_label = handedness.classification[0].label
                tracker = self.drum_trackers.get(hand_label)

                if not tracker:
                    continue

                # Get index finger tip and wrist
                index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]

                x_tip = int(index_tip.x * w)
                y_tip = int(index_tip.y * h)
                tip_pos = (x_tip, y_tip)

                x_wrist = int(wrist.x * w)
                y_wrist = int(wrist.y * h)
                wrist_pos = (x_wrist, y_wrist)

                # Draw drumstick
                tip_color = (0, 255, 0) if hand_label == 'Right' else (255, 0, 0)
                cv2.line(frame, wrist_pos, tip_pos, (150, 150, 150), 8)
                cv2.circle(frame, wrist_pos, 12, (255, 255, 255), -1)
                cv2.circle(frame, tip_pos, 10, tip_color, -1)

                # Update tracker and check for hit
                is_hit = tracker.update(tip_pos, current_time)

                if is_hit:
                    # Check which pad was hit
                    for pad in self.drum_pads:
                        if pad.check_hit(tip_pos, w, h):
                            # Play sound on separate channel (FIXES LAG)
                            sound = self.drum_sounds.get(pad.sound_key)
                            if sound:
                                # Find free channel or force play
                                channel = pygame.mixer.find_channel(True)
                                if channel:
                                    channel.play(sound)
                                pad.activate()
                            break  # Only hit one pad at a time

        # Draw UI
        frame = self._draw_ui(frame)

        return frame

    def _draw_ui(self, frame):
        """Draw drums UI"""
        h, w = frame.shape[:2]

        # Status bar
        cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
        status = "DRUMS: Use index fingers to strike zones quickly!"
        cv2.putText(frame, status, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame

    def stop(self):
        """Stop drums"""
        pygame.mixer.stop()
        print("Drums stopped")


class DrumStickTracker:
    """Track drumstick position and velocity"""

    def __init__(self, hand_label):
        self.hand_label = hand_label
        self.last_pos = None
        self.current_pos = None
        self.velocity = 0
        self.last_hit_time = 0
        self.min_hit_interval = 0.08  # REDUCED from 0.1 for faster response
        self.hit_threshold = 10.0  # REDUCED from 12.0 for easier triggering

    def update(self, pos, current_time):
        """Update position and calculate velocity"""
        self.current_pos = pos

        if self.last_pos is not None:
            dx = self.current_pos[0] - self.last_pos[0]
            dy = self.current_pos[1] - self.last_pos[1]
            distance = np.sqrt(dx**2 + dy**2)
            self.velocity = distance

        self.last_pos = self.current_pos

        # Check for hit
        is_hit = False
        if (self.velocity > self.hit_threshold and
                (current_time - self.last_hit_time) > self.min_hit_interval):
            is_hit = True
            self.last_hit_time = current_time
            self.velocity = 0

        return is_hit


class DrumPad:
    """Drum pad with visual feedback"""

    def __init__(self, name, shape_params, sound_key, color):
        self.name = name
        self.shape_params = shape_params  # (cx, cy, rx, ry) in 0-1000 scale
        self.sound_key = sound_key
        self.color = color
        self.is_active = 0.0
        self.active_decay_rate = 0.85

    def draw(self, frame, h, w):
        """Draw drum pad"""
        cx_rel, cy_rel, rx_rel, ry_rel = self.shape_params

        cx = int(cx_rel * w / 1000)
        cy = int(cy_rel * h / 1000)
        rx = int(rx_rel * w / 1000)
        ry = int(ry_rel * h / 1000)

        # Calculate color with activation
        base_color = self.color
        if self.is_active > 0.1:
            mix = self.is_active
            base_color = (
                int(base_color[0] * (1 - mix) + 255 * mix),
                int(base_color[1] * (1 - mix) + 255 * mix),
                int(base_color[2] * (1 - mix) + 255 * mix)
            )

        self.is_active = max(0.0, self.is_active * self.active_decay_rate)

        # Draw shape
        if self.name == 'KICK':
            cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, base_color, -1)
            cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255), 3)
        else:
            cv2.circle(frame, (cx, cy), rx, base_color, -1)
            cv2.circle(frame, (cx, cy), rx, (255, 255, 255), 3)

        # Draw label
        text = self.name
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = cx - text_size[0] // 2
        text_y = cy + text_size[1] // 2

        cv2.rectangle(frame, (text_x - 5, text_y - text_size[1] - 5),
                      (text_x + text_size[0] + 5, text_y + 5), (0, 0, 0), -1)
        cv2.putText(frame, text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def check_hit(self, hand_pos, w, h):
        """Check if position hits this pad"""
        cx_rel, cy_rel, rx_rel, ry_rel = self.shape_params

        hit_x_rel = hand_pos[0] * 1000 / w
        hit_y_rel = hand_pos[1] * 1000 / h

        dx = hit_x_rel - cx_rel
        dy = hit_y_rel - cy_rel

        if self.name == 'KICK':
            # Ellipse check
            return (dx / rx_rel)**2 + (dy / ry_rel)**2 <= 1.0
        else:
            # Circle check
            return np.sqrt(dx**2 + dy**2) <= rx_rel

    def activate(self):
        """Activate visual feedback"""
        self.is_active = 1.0