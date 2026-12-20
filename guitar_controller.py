"""
Guitar Controller Module - Core Components
Contains synthesizer, note mapping, and support classes
"""

import numpy as np
import pygame
import math
import mediapipe as mp


class EnhancedGuitarSynthesizer:
    """Generate electric guitar sounds with pitch bending and smart cutting"""

    def __init__(self, sample_rate=44100):
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=256)
        pygame.mixer.set_num_channels(64)
        self.sample_rate = sample_rate
        self.sound_cache = {}
        self.active_notes = []
        self.sustain_active = False

    def generate_guitar_tone(self, frequency, duration=4.0, distortion=0.6, velocity=1.0, pitch_bend=0.0):
        """Generate guitar sound with pitch bending and velocity-sensitive harmonics"""
        # Apply pitch bend
        bent_frequency = frequency * (2 ** (pitch_bend / 12))

        # Adjust cache key to include pitch bend
        cache_key = f"{bent_frequency:.1f}_{duration:.1f}_{distortion:.2f}_{velocity:.2f}"
        if cache_key in self.sound_cache:
            return self.sound_cache[cache_key]

        num_samples = int(self.sample_rate * duration)
        samples = np.zeros(num_samples, dtype=np.float32)
        t = np.linspace(0, duration, num_samples)

        # Velocity-sensitive harmonic structure
        base_harmonics = [(1.0, 1.0)]

        if bent_frequency < 100:
            base_harmonics.extend([
                (0.7 * velocity, 2.0),
                (0.2 * velocity, 3.0),
                (0.1 * velocity, 4.0),
            ])
        elif bent_frequency < 150:
            base_harmonics.extend([
                (0.6 * velocity, 2.0),
                (0.35 * velocity, 3.0),
                (0.2 * velocity, 4.0),
            ])
        elif bent_frequency < 200:
            base_harmonics.extend([
                (0.5 * velocity, 2.0),
                (0.45 * velocity, 3.0),
                (0.3 * velocity, 4.0),
                (0.15 * velocity, 5.0),
            ])
        elif bent_frequency < 300:
            base_harmonics.extend([
                (0.45 * velocity, 2.0),
                (0.5 * velocity, 3.0),
                (0.35 * velocity, 4.0),
                (0.25 * velocity, 5.0),
                (0.15 * velocity, 6.0),
            ])
        else:
            base_harmonics.extend([
                (0.4 * velocity, 2.0),
                (0.55 * velocity, 3.0),
                (0.4 * velocity, 4.0),
                (0.3 * velocity, 5.0),
                (0.25 * velocity, 6.0),
                (0.15 * velocity, 7.0),
            ])

        if velocity > 0.7:
            base_harmonics.extend([
                (0.1 * (velocity - 0.7), 8.0),
                (0.08 * (velocity - 0.7), 10.0),
            ])

        # Generate harmonic-rich waveform
        for amplitude, harmonic in base_harmonics:
            samples += amplitude * np.sin(2 * np.pi * bent_frequency * harmonic * t)

        # Apply distortion
        if distortion < 0.3:
            samples = samples * 0.9
        elif distortion < 0.5:
            drive = 1 + distortion * 3
            samples = np.tanh(samples * drive) * 0.85
        elif distortion < 0.7:
            drive = 1 + distortion * 8
            samples = np.tanh(samples * drive)
            samples = np.tanh(samples * 1.5)
        else:
            drive = 1 + distortion * 12
            samples = np.tanh(samples * drive)
            samples = np.tanh(samples * 2.0)
            samples = np.clip(samples * 1.3, -0.95, 0.95)

        # Sub-bass
        if bent_frequency < 200:
            sub_amount = 0.15 + distortion * 0.25
        else:
            sub_amount = 0.05 + distortion * 0.1
        sub_bass = sub_amount * np.sin(2 * np.pi * bent_frequency * 0.5 * t)
        samples += sub_bass

        # Envelope
        attack_samples = int(0.003 * self.sample_rate)
        sustain_samples = int((2.0 if self.sustain_active else 1.5) * self.sample_rate)
        release_samples = num_samples - attack_samples - sustain_samples

        envelope = np.ones(num_samples)
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        envelope[attack_samples:attack_samples + sustain_samples] = 1.0

        release_start = attack_samples + sustain_samples
        if release_samples > 0:
            decay_rate = 2.0 if self.sustain_active else 2.5
            decay_curve = np.exp(-decay_rate * np.linspace(0, 1, release_samples))
            envelope[release_start:] = decay_curve

        samples *= envelope

        # Normalize
        normalization = 0.4 + distortion * 0.3
        samples = samples * normalization

        # Stereo
        left = samples * 1.0
        right = samples * 0.95
        stereo_samples = np.column_stack((left, right))
        audio_data = (stereo_samples * 32767).astype(np.int16)

        sound = pygame.sndarray.make_sound(audio_data)

        if abs(pitch_bend) < 0.01 and len(self.sound_cache) < 100:
            self.sound_cache[cache_key] = sound

        return sound

    def play_note(self, frequency, velocity=1.0, distortion=0.6, pitch_bend=0.0, chord_id=None):
        """Play a note with smart cutting logic"""
        import time

        sound = self.generate_guitar_tone(frequency, duration=4.0, distortion=distortion,
                                          velocity=velocity, pitch_bend=pitch_bend)
        sound.set_volume(velocity * 0.7)
        channel = sound.play()

        note_info = {
            'channel': channel,
            'frequency': frequency,
            'chord_id': chord_id,
            'start_time': time.time(),
            'pitch_bend': pitch_bend
        }
        self.active_notes.append(note_info)

        return sound

    def cut_similar_notes(self, new_chord_id, cut_threshold=0.3):
        """Smart cutting: fade out previous notes based on timing and chord change"""
        import time

        current_time = time.time()
        notes_to_remove = []

        for note_info in self.active_notes:
            if note_info['channel'] is None or not note_info['channel'].get_busy():
                notes_to_remove.append(note_info)
                continue

            time_since_start = current_time - note_info['start_time']

            should_cut = False
            fade_time = 0.1

            if time_since_start < cut_threshold:
                should_cut = True
                fade_time = 0.05
            elif note_info['chord_id'] != new_chord_id and time_since_start < 1.0:
                should_cut = True
                fade_time = 0.15
            elif note_info['chord_id'] == new_chord_id:
                should_cut = False

            if should_cut and note_info['channel']:
                note_info['channel'].fadeout(int(fade_time * 1000))
                notes_to_remove.append(note_info)

        for note in notes_to_remove:
            if note in self.active_notes:
                self.active_notes.remove(note)

    def stop_all_sounds(self):
        """Instantly stop all sounds"""
        pygame.mixer.stop()
        self.active_notes.clear()

    def quick_mute(self):
        """Quick mute with short fade"""
        for note_info in self.active_notes:
            if note_info['channel'] and note_info['channel'].get_busy():
                note_info['channel'].fadeout(50)
        self.active_notes.clear()


class GuitarNoteMapping:
    """Standard guitar tuning and fret positions"""

    STANDARD_TUNING = {
        0: 82.41,   # E2
        1: 110.00,  # A2
        2: 146.83,  # D3
        3: 196.00,  # G3
        4: 246.94,  # B3
        5: 329.63,  # E4
    }

    POWER_CHORDS = {
        'E5': [(0, 0), (1, 2), (2, 2)],
        'A5': [(1, 0), (2, 2), (3, 2)],
        'D5': [(2, 0), (3, 2), (4, 4)],
        'G5': [(3, 0), (4, 4), (5, 5)],
        'C5': [(2, 3), (3, 5), (4, 5)],
    }

    @staticmethod
    def get_frequency(string, fret):
        """Calculate frequency for given string and fret"""
        base_freq = GuitarNoteMapping.STANDARD_TUNING[string]
        return base_freq * (2 ** (fret / 12))

    @staticmethod
    def fingers_to_chord(finger_positions):
        """Map finger positions to chord"""
        fingers_down = sum(finger_positions)

        if fingers_down == 0:
            return 'E5', [(0, 0), (1, 2), (2, 2)]
        elif fingers_down == 1:
            return 'A5', [(1, 0), (2, 2), (3, 2)]
        elif fingers_down == 2:
            return 'D5', [(2, 0), (3, 2), (4, 4)]
        elif fingers_down == 3:
            return 'G5', [(3, 0), (4, 4), (5, 5)]
        elif fingers_down >= 4:
            return 'C5', [(2, 3), (3, 5), (4, 5)]

        return 'E5', [(0, 0), (1, 2), (2, 2)]