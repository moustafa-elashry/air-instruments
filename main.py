import cv2
import mediapipe as mp
import numpy as np
import time
from piano import PianoInstrument
from flute import FluteInstrument
from drums import DrumsInstrument

# NEW: Global state to track mouse clicks
class MouseState:
    def __init__(self):
        self.clicked = False
        self.x = 0
        self.y = 0

MOUSE = MouseState()

# NEW: Mouse callback function for OpenCV window
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        MOUSE.clicked = True
        MOUSE.x = x
        MOUSE.y = y

class InstrumentSwitcher:
    def __init__(self):
        # Initialize MediaPipe Hands for instrument control only (not for switching)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Initialize instruments
        print("\n🎵 Initializing instruments...")
        self.instruments = {
            0: PianoInstrument(),
            1: FluteInstrument(),
            2: DrumsInstrument()
        }
        self.instrument_names = {
            0: "PIANO",
            1: "FLUTE",
            2: "DRUMS"
        }
        # MODIFIED: Removed emojis to fix the rendering issue (question marks)
        self.instrument_icons = {
            0: " ", # Removed 🎹
            1: " ", # Removed 🎺
            2: " "  # Removed 🥁
        }
        self.current_instrument_idx = 0

        # Gesture detection state
        self.last_switch_time = 0
        self.switch_cooldown = 0.5

        # Visual feedback
        self.switch_flash_duration = 0
        self.flash_start_time = 0

        # Button parameters
        self.button_rect = None

    def switch_instrument(self):
        """Switch to the next instrument"""
        current_time = time.time()

        if current_time - self.last_switch_time < self.switch_cooldown:
            return

        # Stop current instrument
        self.instruments[self.current_instrument_idx].stop()

        # Switch to the next instrument
        self.current_instrument_idx = (self.current_instrument_idx + 1) % len(self.instruments)

        self.last_switch_time = current_time
        self.flash_start_time = current_time
        self.switch_flash_duration = 0.8

        instrument_display = f"{self.instrument_icons[self.current_instrument_idx]} {self.instrument_names[self.current_instrument_idx]}"
        print(f"\n🔄 Switched to: {instrument_display}")

    def _draw_button(self, frame, w, h):
        """Draws the clickable button and returns its bounding box"""
        # Button location (Top Right)
        button_width = 150
        button_height = 50
        padding = 20

        x_start = w - button_width - padding
        y_start = padding
        x_end = w - padding
        y_end = padding + button_height

        self.button_rect = (x_start, y_start, x_end, y_end)

        # Draw button
        base_color = (100, 100, 255) # Blue
        cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), base_color, -1)
        cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (255, 255, 255), 3)

        # Draw text
        text = "NEXT (Click)"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = x_start + (button_width - text_size[0]) // 2
        text_y = y_start + (button_height + text_size[1]) // 2

        cv2.putText(frame, text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return self.button_rect

    def draw_switch_indicator(self, frame):
        """Draw instrument indicator and button"""
        h, w = frame.shape[:2]

        # Top banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        icon = self.instrument_icons[self.current_instrument_idx]
        name = self.instrument_names[self.current_instrument_idx]

        current_time = time.time()
        if current_time - self.flash_start_time < self.switch_flash_duration:
            pulse = int(abs(np.sin((current_time - self.flash_start_time) * 10)) * 255)
            text_color = (pulse, 255, pulse)
            thickness = 4
        else:
            text_color = (255, 255, 255)
            thickness = 2

        # Draw icon and name
        # Adjusted position for when the icon is an empty string
        icon_x = 20
        icon_w = 40 # Estimated width of the icon area

        cv2.putText(frame, icon, (icon_x, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, text_color, thickness)

        # Start name text further left since the icon is blank
        cv2.putText(frame, name, (icon_x + 5, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, thickness)

        # Draw the NEXT button (Right side)
        self._draw_button(frame, w, h)

        return frame

    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Set up window and mouse callback
        window_name = 'Multi-Instrument Controller - Press Q to Quit'
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        print("\n" + "="*70)
        print("🎵 MULTI-INSTRUMENT HAND CONTROLLER")
        print("="*70)
        print("\n📋 CONTROLS:")
        print("  • CLICK the 'NEXT' button on the screen to switch instruments")
        print("  • Each instrument has its own playing controls")
        print("  • Press 'Q' or ESC to quit")
        print("\n🎼 INSTRUMENTS:")
        print("  1. PIANO - Bend fingers to play, move up/down for pitch")
        print("  2. FLUTE - Cover holes with left hand, control breath with right")
        print("  3. DRUMS - Use index fingers as drumsticks")
        print("       • Strike drum pads quickly to trigger sounds")
        print("       • Both hands work independently")
        print("       • 7 pads: Crash, Ride, Toms, Snare, Hi-Hat, Kick")
        print("\n" + "="*70 + "\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break

                frame = cv2.flip(frame, 1)

                # Process current instrument
                current_instrument = self.instruments[self.current_instrument_idx]
                frame = current_instrument.process_frame(frame)

                # Draw switch indicator and button
                frame = self.draw_switch_indicator(frame)

                # --- BUTTON CLICK HANDLING ---
                if MOUSE.clicked and self.button_rect:
                    x_start, y_start, x_end, y_end = self.button_rect

                    if x_start <= MOUSE.x <= x_end and y_start <= MOUSE.y <= y_end:
                        self.switch_instrument()

                    MOUSE.clicked = False

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q') or key == 27:
                    break

        except KeyboardInterrupt:
            print("\n⌨️ Interrupted by user")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("\n🧹 Cleaning up...")
            for instrument in self.instruments.values():
                instrument.stop()
            cap.release()
            cv2.destroyAllWindows()
            self.hands.close()
            print("✅ Goodbye! 👋")


if __name__ == "__main__":
    try:
        switcher = InstrumentSwitcher()
        switcher.run()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Install: pip install opencv-python mediapipe sounddevice pygame numpy")
        print("2. Make sure your webcam is available")
        print("3. Check that audio devices are working")
        print("4. Ensure piano.py, flute.py, and drums.py are in the same directory")