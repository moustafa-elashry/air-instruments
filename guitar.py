"""
Guitar instrument wrapper for the multi-instrument controller
Wraps the EnhancedHandGuitarController to match the instrument interface
"""

import cv2
import numpy as np
from collections import deque
import time


class GuitarInstrument:
    """Wrapper for the enhanced guitar controller"""

    def __init__(self):
        print("🎸 Initializing Guitar...")

        # Import the guitar controller components
        from guitar_controller import (
            EnhancedGuitarSynthesizer,
            GuitarNoteMapping,
            mp, pygame
        )

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Initialize synthesizer
        self.synth = EnhancedGuitarSynthesizer()

        # Strum detection
        self.right_hand_history = deque(maxlen=5)
        self.last_strum_time = 0
        self.strum_cooldown = 0.12
        self.last_strum_direction = 0

        # Current chord
        self.current_chord = None
        self.current_chord_name = "E5"
        self.chord_change_count = 0

        # Distortion control
        self.distortion_level = 0.5

        # Palm mute
        self.palm_mute_active = False

        # Velocity tracking
        self.velocity_history = deque(maxlen=5)

        # Pitch bend control
        self.pitch_bend = 0.0
        self.pitch_bend_history = deque(maxlen=3)

        # Vibrato detection
        self.vibrato_active = False
        self.vibrato_rate = 0.0
        self.left_hand_x_history = deque(maxlen=10)

        # Stats
        self.strum_count = 0
        self.note_changes = 0

        # Visual
        self.beat_pulse = 0
        self.pitch_bend_visual = 0.0

        print("✅ Guitar ready")

    def calculate_finger_states(self, landmarks):
        """Determine which fingers are pressed down"""
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]

        finger_states = []
        for tip_idx, pip_idx in zip(finger_tips, finger_pips):
            tip = landmarks[tip_idx]
            pip = landmarks[pip_idx]
            is_curled = tip.y > pip.y + 0.03
            finger_states.append(is_curled)

        return finger_states

    def detect_strum_with_bend(self, hand_landmarks):
        """Detect strumming motion AND horizontal position for pitch bending"""
        from guitar_controller import GuitarNoteMapping

        wrist = hand_landmarks[0]
        current_pos = np.array([wrist.x, wrist.y])

        self.right_hand_history.append({
            'pos': current_pos,
            'time': time.time()
        })

        # Calculate pitch bend from X position
        x_pos = wrist.x
        if x_pos < 0.3:
            pitch_bend = -(0.3 - x_pos) * 6.0
        elif x_pos > 0.7:
            pitch_bend = (x_pos - 0.7) * 6.0
        else:
            pitch_bend = 0.0

        pitch_bend = max(-2.0, min(2.0, pitch_bend))
        self.pitch_bend_history.append(pitch_bend)

        if len(self.pitch_bend_history) > 0:
            self.pitch_bend = sum(self.pitch_bend_history) / len(self.pitch_bend_history)
        else:
            self.pitch_bend = pitch_bend

        if len(self.right_hand_history) < 3:
            return False, 0, 0, self.pitch_bend

        # Calculate vertical movement for strum
        positions = [h['pos'] for h in self.right_hand_history]
        velocities = [positions[i][1] - positions[i-1][1]
                      for i in range(1, len(positions))]

        avg_velocity = np.mean(velocities)
        velocity_magnitude = abs(avg_velocity)

        direction = 1 if avg_velocity > 0 else -1

        current_time = time.time()
        time_since_last = current_time - self.last_strum_time
        direction_changed = (direction != self.last_strum_direction)

        is_strum = (velocity_magnitude > 0.02 and
                    (time_since_last > self.strum_cooldown or
                     (direction_changed and time_since_last > 0.05)))

        if is_strum:
            self.last_strum_time = current_time
            self.last_strum_direction = direction
            self.strum_count += 1

        return is_strum, direction, velocity_magnitude, self.pitch_bend

    def detect_vibrato(self, hand_landmarks):
        """Detect finger wiggle for vibrato effect"""
        middle_finger_tip = hand_landmarks[12]
        self.left_hand_x_history.append(middle_finger_tip.x)

        if len(self.left_hand_x_history) < 10:
            return False, 0.0

        x_positions = list(self.left_hand_x_history)
        variance = np.var(x_positions)

        self.vibrato_active = variance > 0.0001
        self.vibrato_rate = min(8.0, variance * 10000)

        return self.vibrato_active, self.vibrato_rate

    def process_left_hand(self, hand_landmarks):
        """Process left hand for chord, distortion, palm mute, and vibrato"""
        from guitar_controller import GuitarNoteMapping

        finger_states = self.calculate_finger_states(hand_landmarks)
        chord_name, chord_notes = GuitarNoteMapping.fingers_to_chord(finger_states)

        # Distortion from wrist height
        wrist_y = hand_landmarks[0].y
        self.distortion_level = 0.15 + (1.0 - wrist_y) * 0.8
        self.distortion_level = max(0.15, min(0.95, self.distortion_level))

        # Palm mute from Z depth
        wrist_z = hand_landmarks[0].z
        self.palm_mute_active = wrist_z > -0.05

        # Vibrato detection
        self.detect_vibrato(hand_landmarks)

        # Chord change detection
        chord_changed = (chord_name != self.current_chord_name)

        if chord_changed:
            self.current_chord_name = chord_name
            self.current_chord = chord_notes
            self.note_changes += 1
            self.chord_change_count += 1

        return chord_name, chord_notes, finger_states

    def play_chord(self, chord_notes, velocity=1.0, pitch_bend=0.0):
        """Play chord with smart cutting and pitch bending"""
        from guitar_controller import GuitarNoteMapping

        distortion = self.distortion_level

        if self.palm_mute_active:
            velocity = velocity * 0.4
            distortion = distortion * 0.6

        self.velocity_history.append(velocity)

        # Smart cutting
        chord_id = self.current_chord_name + str(self.chord_change_count)
        self.synth.cut_similar_notes(chord_id, cut_threshold=0.3)

        # Play new notes with pitch bend
        for string, fret in chord_notes:
            freq = GuitarNoteMapping.get_frequency(string, fret)
            blend_volume = velocity * 0.65
            self.synth.play_note(freq, blend_volume, distortion, pitch_bend, chord_id)

        self.beat_pulse = 1.0
        self.pitch_bend_visual = pitch_bend

    def process_frame(self, frame):
        """Process video frame for guitar - matches instrument interface"""
        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        chord_name = self.current_chord_name
        finger_states = [False] * 4
        strum_flash = 0

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                hand_label = handedness.classification[0].label

                if hand_label == "Left":
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        self.mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2)
                    )

                    chord_name, chord_notes, finger_states = self.process_left_hand(
                        hand_landmarks.landmark
                    )
                    self.current_chord = chord_notes

                elif hand_label == "Right":
                    is_strum, direction, velocity, pitch_bend = self.detect_strum_with_bend(
                        hand_landmarks.landmark
                    )

                    if is_strum and self.current_chord:
                        self.mp_draw.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                            self.mp_draw.DrawingSpec(color=(255, 100, 0), thickness=2, circle_radius=2),
                            self.mp_draw.DrawingSpec(color=(255, 200, 0), thickness=2)
                        )

                        volume = min(0.9, velocity * 20)
                        self.play_chord(self.current_chord, volume, pitch_bend)
                        strum_flash = 1.0

        # Draw guitar UI
        frame = self._draw_guitar_ui(frame, chord_name, finger_states, strum_flash)

        return frame

    def _draw_guitar_ui(self, frame, chord_name, finger_states, strum_indicator):
        """Draw simplified guitar UI for multi-instrument view"""
        h, w = frame.shape[:2]

        # Status display
        cv2.putText(frame, f"GUITAR - Chord: {chord_name}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Pitch bend indicator
        if abs(self.pitch_bend) > 0.1:
            bend_text = f"BEND: {self.pitch_bend:+.1f}ST"
            cv2.putText(frame, bend_text, (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 255), 2)

        # Palm mute
        if self.palm_mute_active:
            cv2.putText(frame, "MUTED", (20, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)

        # Distortion level
        dist_text = f"Gain: {int(self.distortion_level * 100)}%"
        cv2.putText(frame, dist_text, (w - 200, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        return frame

    def stop(self):
        """Stop guitar sounds"""
        self.synth.stop_all_sounds()
        print("Guitar stopped")