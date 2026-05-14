import cv2
import numpy as np
import sys
from typing import List, Tuple, Dict, Any, Optional

# Wrap the mediapipe import in a try-except block to handle missing dependency gracefully.
try:
    import mediapipe as mp
except ImportError:
    # If mediapipe is not found, mark mp as None and let subsequent code handle it.
    # A more robust application might have a fallback or exit gracefully here.
    # For now, we'll ensure that the MediaPipePoseEstimator class checks for its availability.
    print("\nERROR: The 'mediapipe' library is not found. "
          "Please install it using 'pip install mediapipe'. "
          "Core computer vision functionality will be disabled or fail.\n", file=sys.stderr)
    mp = None

from config import Config
from utils.drawing import draw_line, draw_circle, draw_text

class BodyPart:
    """
    Represents a named body part, typically a landmark from a pose estimation model.
    """
    def __init__(self, name: str, x: float, y: float, z: float, visibility: float):
        self.name = name
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility

    def to_pixel_coords(self, frame_width: int, frame_height: int) -> Tuple[int, int]:
        """Converts normalized coordinates to pixel coordinates."""
        return int(self.x * frame_width), int(self.y * frame_height)

class PoseEstimator:
    """
    Abstract base class for pose estimation models.
    """
    def process_frame(self, frame: np.ndarray) -> Optional[Dict[str, BodyPart]]:
        """
        Processes a single video frame to estimate body pose.

        Args:
            frame (np.ndarray): The input video frame.

        Returns:
            Optional[Dict[str, BodyPart]]: A dictionary mapping landmark names to BodyPart objects,
                                           or None if no pose is detected.
        """
        raise NotImplementedError

class MediaPipePoseEstimator(PoseEstimator):
    """
    Pose estimator using Google's MediaPipe Pose model.
    """
    def __init__(self,
                 static_image_mode: bool = False,
                 model_complexity: int = 1,
                 detection_confidence: float = 0.5,
                 tracking_confidence: float = 0.5):
        """
        Initializes the MediaPipe Pose Estimator.

        Args:
            static_image_mode (bool): If true, treats the input images as a static batch.
                                      Useful for images, less so for video streams.
            model_complexity (int): Complexity of the pose landmark model: 0, 1, or 2.
            detection_confidence (float): Minimum confidence value ([0.0, 1.0]) for person detection to be considered successful.
            tracking_confidence (float): Minimum confidence value ([0.0, 1.0]) for the landmark tracker to be considered successful.
        """
        if mp is None:
            # If mediapipe failed to import, this estimator cannot function.
            raise RuntimeError(
                "MediaPipe library is not available. Cannot initialize MediaPipePoseEstimator. "
                "Please ensure 'mediapipe' is installed."
            )
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self._last_landmarks: Optional[mp.solutions.pose.PoseLandmarks] = None

    def process_frame(self, frame: np.ndarray) -> Optional[Dict[str, BodyPart]]:
        """
        Processes a single video frame using MediaPipe Pose.

        Args:
            frame (np.ndarray): The input video frame in BGR format.

        Returns:
            Optional[Dict[str, BodyPart]]: A dictionary mapping landmark names to BodyPart objects,
                                           or None if no pose is detected.
        """
        # Convert the BGR image to RGB.
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False # To improve performance, optionally mark the image as not writeable to pass by reference.

        results = self._pose.process(image_rgb)

        image_rgb.flags.writeable = True # Mark image as writeable again

        if not results.pose_landmarks:
            self._last_landmarks = None
            return None

        self._last_landmarks = results.pose_landmarks
        landmarks_dict = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            landmark_name = self._mp_pose.PoseLandmark(idx).name
            landmarks_dict[landmark_name] = BodyPart(
                name=landmark_name,
                x=landmark.x,
                y=landmark.y,
                z=landmark.z,
                visibility=landmark.visibility
            )
        return landmarks_dict

    def close(self):
        """Releases MediaPipe resources."""
        if self._pose: # Only close if it was successfully initialized
            self._pose.close()


class VisionAnalyzer:
    """
    Processes video frames to perform body measurement and analyze movement patterns.
    Orchestrates the pose estimation and provides drawing capabilities.
    """
    def __init__(self, config: Config):
        """
        Initializes the VisionAnalyzer with the given configuration.

        Args:
            config (Config): Application configuration settings.
        """
        self._config = config
        self._pose_estimator: Optional[PoseEstimator] = None
        self._initialize_pose_estimator()
        self._frame_width: int = config.CV_INPUT_RESOLUTION_WIDTH
        self._frame_height: int = config.CV_INPUT_RESOLUTION_HEIGHT

    def _initialize_pose_estimator(self) -> None:
        """Initializes the selected pose estimation model."""
        if self._config.CV_MODEL_TYPE == "mediapipe_pose":
            if mp is None:
                # If mediapipe is not imported, we cannot use MediaPipePoseEstimator.
                # Raise an error or set a dummy estimator. Raising an error is more explicit.
                raise RuntimeError(
                    f"Configuration requires 'mediapipe_pose' but the 'mediapipe' library is not installed."
                )
            self._pose_estimator = MediaPipePoseEstimator(
                model_complexity=self._config.CV_MODEL_COMPLEXITY,
                detection_confidence=self._config.CV_DETECTION_CONFIDENCE,
                tracking_confidence=self._config.CV_TRACKING_CONFIDENCE
            )
        else:
            raise ValueError(f"Unsupported CV_MODEL_TYPE: {self._config.CV_MODEL_TYPE}")

    def analyze_frame(self, frame: np.ndarray) -> Tuple[Optional[Dict[str, BodyPart]], np.ndarray]:
        """
        Processes a single video frame to detect pose and draw overlays.

        Args:
            frame (np.ndarray): The raw video frame in BGR format.

        Returns:
            Tuple[Optional[Dict[str, BodyPart]], np.ndarray]: A tuple containing:
                - A dictionary of detected BodyPart objects (or None if no pose).
                - The frame with visual overlays drawn.
        """
        # Resize frame for consistent CV input
        resized_frame = cv2.resize(frame, (self._frame_width, self._frame_height))

        landmarks = None
        if self._pose_estimator:
            landmarks = self._pose_estimator.process_frame(resized_frame)

        annotated_frame = resized_frame.copy()
        if landmarks:
            self._draw_landmarks_and_connections(annotated_frame, landmarks)
            # Example: Draw estimated arm length
            left_shoulder = landmarks.get("LEFT_SHOULDER")
            left_elbow = landmarks.get("LEFT_ELBOW")
            left_wrist = landmarks.get("LEFT_WRIST")

            if left_shoulder and left_elbow and left_wrist:
                shoulder_px = left_shoulder.to_pixel_coords(self._frame_width, self._frame_height)
                elbow_px = left_elbow.to_pixel_coords(self._frame_width, self._frame_height)
                wrist_px = left_wrist.to_pixel_coords(self._frame_width, self._frame_height)

                # Simple Euclidean distance for "arm length" as an example
                upper_arm_len = np.linalg.norm(np.array(shoulder_px) - np.array(elbow_px))
                lower_arm_len = np.linalg.norm(np.array(elbow_px) - np.array(wrist_px))
                total_arm_len = upper_arm_len + lower_arm_len

                draw_text(annotated_frame, f"Left Arm: {total_arm_len:.0f}px", (10, 30), color=(0, 255, 255))

            # TODO: Implement more sophisticated measurement and movement analysis here
            # e.g., angle calculations for joints, tracking range of motion, counting reps.

        return landmarks, annotated_frame

    def _draw_landmarks_and_connections(self, frame: np.ndarray, landmarks: Dict[str, BodyPart]) -> None:
        """
        Draws detected landmarks and their connections on the frame.
        """
        if not landmarks:
            return

        if mp is None: # Cannot draw connections if mediapipe definitions are missing
             return

        mp_pose_connections = mp.solutions.pose.POSE_CONNECTIONS
        frame_width, frame_height = frame.shape[1], frame.shape[0]

        # Draw connections
        for connection in mp_pose_connections:
            start_landmark_name = mp.solutions.pose.PoseLandmark(connection[0]).name
            end_landmark_name = mp.solutions.pose.PoseLandmark(connection[1]).name

            start_body_part = landmarks.get(start_landmark_name)
            end_body_part = landmarks.get(end_landmark_name)

            if start_body_part and end_body_part and \
               start_body_part.visibility > self._config.CV_DETECTION_CONFIDENCE and \
               end_body_part.visibility > self._config.CV_DETECTION_CONFIDENCE:
                p1 = start_body_part.to_pixel_coords(frame_width, frame_height)
                p2 = end_body_part.to_pixel_coords(frame_width, frame_height)
                draw_line(frame, p1, p2, color=(0, 255, 0), thickness=2)

        # Draw landmarks as circles
        for landmark_name, body_part in landmarks.items():
            if body_part.visibility > self._config.CV_DETECTION_CONFIDENCE:
                center = body_part.to_pixel_coords(frame_width, frame_height)
                draw_circle(frame, center, radius=5, color=(0, 0, 255), thickness=-1) # Red filled circle for landmarks

    def close(self) -> None:
        """
        Releases any resources held by the VisionAnalyzer, such as the pose estimator.
        """
        if self._pose_estimator:
            self._pose_estimator.close()
            self._pose_estimator = None

# Example usage (for testing purposes)
if __name__ == "__main__":
    # Create a dummy config
    class TestConfig(Config):
        CV_MODEL_TYPE: str = "mediapipe_pose"
        CV_MODEL_COMPLEXITY: int = 0  # Use a lighter model for quick testing
        CV_DETECTION_CONFIDENCE: float = 0.5
        CV_TRACKING_CONFIDENCE: float = 0.5
        CV_INPUT_RESOLUTION_WIDTH: int = 640
        CV_INPUT_RESOLUTION_HEIGHT: int = 480

    test_config = TestConfig()

    analyzer = None # Initialize to None in case creation fails
    cap = None
    try:
        analyzer = VisionAnalyzer(test_config)

        # Open webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open video stream.", file=sys.stderr)
            sys.exit(1) # Exit if webcam fails, it's a critical resource

        print("Vision Analyzer Test: Press 'q' to quit.")


        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.", file=sys.stderr)
                break

            # Analyze the frame
            landmarks, annotated_frame = analyzer.analyze_frame(frame)

            # Display the annotated frame
            cv2.imshow("Annotated Frame", annotated_frame)

            # Print some landmark info for verification
            if landmarks:
                if "NOSE" in landmarks:
                    nose_coords = landmarks["NOSE"].to_pixel_coords(test_config.CV_INPUT_RESOLUTION_WIDTH, test_config.CV_INPUT_RESOLUTION_HEIGHT)
                    # print(f"Nose: {nose_coords}, Visibility: {landmarks['NOSE'].visibility:.2f}")
                if "LEFT_WRIST" in landmarks:
                    left_wrist_coords = landmarks["LEFT_WRIST"].to_pixel_coords(test_config.CV_INPUT_RESOLUTION_WIDTH, test_config.CV_INPUT_RESOLUTION_HEIGHT)
                    # print(f"Left Wrist: {left_wrist_coords}, Visibility: {landmarks['LEFT_WRIST'].visibility:.2f}")


            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except RuntimeError as e:
        print(f"Application Error: {e}", file=sys.stderr)
    except Exception as e: # Catch other potential errors during execution
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()
        if analyzer:
            analyzer.close()
        print("Vision Analyzer Test Finished.")