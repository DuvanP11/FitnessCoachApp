import cv2
import numpy as np
import time
from config import Config
from utils.drawing import draw_text, draw_line
from typing import Tuple

# Define a DummyTrainer class for graceful degradation if the actual Trainer cannot be imported.
class DummyTrainer:
    """
    A placeholder Trainer class used when the core.trainer module cannot be loaded,
    often due to missing dependencies like mediapipe. It allows the application
    to run without crashing, albeit with no actual training functionality.
    """
    def __init__(self, config: Config):
        print("WARNING: Initializing DummyTrainer. Core vision functionality will be disabled.")
        self.config = config
        self._session_active = False

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Processes a video frame but performs no actual analysis.
        Draws an informative message on the frame.
        """
        draw_text(frame, "Trainer unavailable! (Missing core.trainer/mediapipe)", (10, 60), color=(0, 0, 255), font_scale=0.8)
        draw_text(frame, "Press 's' to simulate session start (no effect).", (10, 90), color=(255, 255, 255), font_scale=0.7)
        draw_text(frame, "Press 'q' to quit.", (10, 120), color=(255, 255, 255), font_scale=0.7)
        return frame, self._session_active

    def start_session(self) -> None:
        """Simulates starting a session."""
        print("DummyTrainer cannot start a real training session.")
        self._session_active = True

    def end_session(self) -> None:
        """Simulates ending a session."""
        print("DummyTrainer cannot end a real training session.")
        self._session_active = False


def main() -> None:
    """
    The main entry point for the Fitness AI Coach application.
    Initializes components, captures video input, and runs the core training loop.
    """
    config = Config()

    # Initialize video capture
    cap = cv2.VideoCapture(0)  # 0 for default webcam

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    # Set camera resolution if specified in config
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CV_INPUT_RESOLUTION_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CV_INPUT_RESOLUTION_HEIGHT)

    trainer_class = None
    try:
        # Attempt to import the real Trainer class
        from core.trainer import Trainer
        trainer_class = Trainer
        print("Real Trainer module imported successfully.")
    except ImportError as e:
        print(f"Error importing Trainer module: {e}")
        print("This often indicates a missing core module or an unfulfilled dependency (e.g., 'mediapipe').")
        print("Falling back to DummyTrainer. Core computer vision functionality will be disabled.")
        trainer_class = DummyTrainer
    except Exception as e:
        # Catch other potential errors during module import/definition
        print(f"Error during Trainer module import or definition (non-ImportError): {e}")
        print("Falling back to DummyTrainer. Core computer vision functionality will be disabled.")
        trainer_class = DummyTrainer

    # Initialize the trainer instance using the determined class (real or dummy)
    trainer = None
    try:
        trainer = trainer_class(config)
    except Exception as e:
        print(f"Error initializing Trainer instance: {e}")
        print("This indicates a critical problem even with the fallback. Exiting.")
        cap.release()
        cv2.destroyAllWindows()
        return

    print("Fitness AI Coach started. Press 'q' to quit.")

    frame_count = 0
    start_time = time.time()
    session_active = False # Track session state, managed by trainer.process_frame

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Flip the frame horizontally for a mirror effect, common for webcam apps
        frame = cv2.flip(frame, 1)

        # Process the frame using the trainer. Trainer object is guaranteed to exist.
        processed_frame, current_session_active = trainer.process_frame(frame)
        session_active = current_session_active # Update session state from trainer

        # Display FPS
        frame_count += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1:  # Update FPS every second
            fps = frame_count / elapsed_time
            draw_text(processed_frame, f"FPS: {int(fps)}", (10, 30), color=config.DISPLAY_TEXT_COLOR_FPS, font_scale=0.7)
            frame_count = 0
            start_time = time.time()

        cv2.imshow(config.DISPLAY_WINDOW_TITLE, processed_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quit signal received. Shutting down.")
            break
        elif key == ord('s') and not session_active:
            print("Starting new training session...")
            trainer.start_session()
        elif key == ord('e') and session_active:
            print("Ending training session...")
            trainer.end_session()

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Application shut down gracefully.")


if __name__ == "__main__":
    main()