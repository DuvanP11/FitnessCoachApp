import cv2
import numpy as np
import time
from typing import Dict, Any, Tuple, Optional

from config import Config
from vision.analyzer import PoseEstimator, MediaPipePoseEstimator, BodyPart
from ai.feedback import ClaudeAIFeedback
from data.metrics import MetricsManager
from utils.drawing import draw_line, draw_circle, draw_text

class RepCounter:
    """
    Counts repetitions for a specific exercise based on body landmark positions.
    This is a simplified example; a real-world counter would be more sophisticated.
    """
    def __init__(self, exercise_name: str, min_angle: float, max_angle: float, angle_landmarks: Tuple[str, str, str]):
        self.exercise_name = exercise_name
        self.min_angle = min_angle  # Angle at bottom of movement (e.g., full squat)
        self.max_angle = max_angle  # Angle at top of movement (e.g., standing upright)
        self.angle_landmarks = angle_landmarks # (landmark1, landmark2, landmark3) for angle calculation
        self._reps = 0
        self._stage = "up" # "up" or "down"
        self._start_time = time.time()
        self._last_rep_time = time.time()

    def _calculate_angle(self, p1: BodyPart, p2: BodyPart, p3: BodyPart) -> float:
        """Calculates the angle between three body parts (p2 is the vertex)."""
        v1 = np.array([p1.x - p2.x, p1.y - p2.y])
        v2 = np.array([p3.x - p2.x, p3.y - p2.y])

        dot_product = np.dot(v1, v2)
        magnitude_v1 = np.linalg.norm(v1)
        magnitude_v2 = np.linalg.norm(v2)

        if magnitude_v1 == 0 or magnitude_v2 == 0:
            return 180.0 # Default to straight if points are co-located

        angle_rad = np.arccos(dot_product / (magnitude_v1 * magnitude_v2))
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    def update(self, landmarks: Dict[str, BodyPart]) -> int:
        """
        Updates the rep count based on the current pose.

        Args:
            landmarks: A dictionary of detected body parts.

        Returns:
            The current number of repetitions.
        """
        try:
            p1 = landmarks[self.angle_landmarks[0]]
            p2 = landmarks[self.angle_landmarks[1]]
            p3 = landmarks[self.angle_landmarks[2]]
        except KeyError:
            return self._reps # Not all required landmarks are visible

        current_angle = self._calculate_angle(p1, p2, p3)

        if current_angle < self.min_angle: # Example: Full squat position
            self._stage = "down"
        if current_angle > self.max_angle and self._stage == "down": # Example: Back to standing
            self._stage = "up"
            self._reps += 1
            self._last_rep_time = time.time()

        return self._reps

    @property
    def reps(self) -> int:
        return self._reps

    def reset(self) -> None:
        """Resets the rep counter."""
        self._reps = 0
        self._stage = "up"
        self._start_time = time.time()
        self._last_rep_time = time.time()

class TrainingSession:
    """
    Orchestrates an individual training session, coordinating computer vision
    analysis, AI-driven coaching feedback, and performance metric logging.
    """
    def __init__(self, config: Config, user_id: str = "default_user"):
        """
        Initializes a new training session.

        Args:
            config: The application's configuration settings.
            user_id: The ID of the current user.
        """
        self._config = config
        self._user_id = user_id
        self._metrics_manager = MetricsManager()
        self._feedback_generator = ClaudeAIFeedback(config)
        self._pose_estimator: PoseEstimator = self._initialize_pose_estimator()
        self._current_exercise: Optional[str] = None
        self._rep_counter: Optional[RepCounter] = None
        self._session_start_time = time.time()
        self._last_feedback_time = time.time()
        self._feedback_interval = 10 # seconds
        self._current_feedback: str = "Welcome! Let's get started."
        self._last_total_reps: int = 0
        self._reps_in_interval: int = 0

        self._setup_exercise_logic("squats") # Default exercise for demonstration

    def _initialize_pose_estimator(self) -> PoseEstimator:
        """Initializes the appropriate pose estimator based on configuration."""
        if self._config.CV_MODEL_TYPE == "mediapipe_pose":
            return MediaPipePoseEstimator(
                model_complexity=self._config.CV_MODEL_COMPLEXITY,
                detection_confidence=self._config.CV_DETECTION_CONFIDENCE,
                tracking_confidence=self._config.CV_TRACKING_CONFIDENCE
            )
        else:
            raise ValueError(f"Unsupported CV_MODEL_TYPE: {self._config.CV_MODEL_TYPE}")

    def _setup_exercise_logic(self, exercise_name: str) -> None:
        """
        Sets up the rep counting logic for a given exercise.
        This is a placeholder and should be expanded for more exercises.
        """
        self._current_exercise = exercise_name
        if exercise_name == "squats":
            # Example for squats: angle at knee (landmarks HIP, KNEE, ANKLE)
            self._rep_counter = RepCounter(
                exercise_name="Squats",
                min_angle=70,  # Roughly a deep squat angle
                max_angle=170, # Roughly standing straight angle
                angle_landmarks=("right_hip", "right_knee", "right_ankle")
            )
        else:
            self._rep_counter = None
            self._current_feedback = f"Exercise '{exercise_name}' is not yet supported for rep counting."

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Processes a single video frame, performs analysis, updates metrics,
        and generates visual overlays.

        Args:
            frame: The current video frame from the camera.

        Returns:
            A tuple containing:
            - The annotated frame with overlays.
            - A dictionary of current session performance metrics.
        """
        annotated_frame = frame.copy()
        frame_height, frame_width, _ = frame.shape

        landmarks = self._pose_estimator.process_frame(frame)
        current_reps = 0
        if landmarks:
            self._draw_pose_landmarks(annotated_frame, landmarks, frame_width, frame_height)

            if self._rep_counter:
                current_reps = self._rep_counter.update(landmarks)
                self._reps_in_interval = current_reps - self._last_total_reps
                self._last_total_reps = current_reps
                draw_text(annotated_frame, f"Reps: {current_reps}", (10, 30), color=(0, 255, 255))

        # Generate feedback periodically
        if time.time() - self._last_feedback_time > self._feedback_interval:
            self._last_feedback_time = time.time()
            self._current_feedback = self._generate_ai_feedback(current_reps, self._reps_in_interval)
            self._reps_in_interval = 0 # Reset for next interval

        draw_text(annotated_frame, self._current_feedback, (10, frame_height - 30), color=(255, 255, 0), font_scale=0.7)

        session_metrics = {
            "exercise": self._current_exercise,
            "reps_completed": current_reps,
            "session_duration": int(time.time() - self._session_start_time),
            "feedback": self._current_feedback
        }
        return annotated_frame, session_metrics

    def _draw_pose_landmarks(self, frame: np.ndarray, landmarks: Dict[str, BodyPart], frame_width: int, frame_height: int) -> None:
        """
        Draws the detected pose landmarks and connections on the frame.
        """
        connections = [
            ("nose", "left_eye"), ("left_eye", "left_ear"),
            ("nose", "right_eye"), ("right_eye", "right_ear"),
            ("left_shoulder", "right_shoulder"),
            ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
            ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
            ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
            ("left_ankle", "left_foot_index"), ("right_ankle", "right_foot_index")
        ]

        # Draw connections
        for p1_name, p2_name in connections:
            if p1_name in landmarks and p2_name in landmarks:
                p1_pixel = landmarks[p1_name].to_pixel_coords(frame_width, frame_height)
                p2_pixel = landmarks[p2_name].to_pixel_coords(frame_width, frame_height)
                draw_line(frame, p1_pixel, p2_pixel, color=(0, 255, 0), thickness=2)

        # Draw landmarks
        for name, bp in landmarks.items():
            pixel_coords = bp.to_pixel_coords(frame_width, frame_height)
            draw_circle(frame, pixel_coords, radius=5, color=(0, 0, 255), thickness=-1)
            # draw_text(frame, name, (pixel_coords[0] + 5, pixel_coords[1] - 5), font_scale=0.4, color=(255,255,255)) # For debugging landmark names

    def _generate_ai_feedback(self, total_reps: int, reps_this_interval: int) -> str:
        """
        Generates AI-driven feedback based on current performance.
        """
        performance_metrics = {
            "exercise": self._current_exercise,
            "total_reps": total_reps,
            "reps_this_interval": reps_this_interval,
            "duration_minutes": int((time.time() - self._session_start_time) / 60)
        }
        user_context = {
            "user_id": self._user_id,
            "session_type": "workout" # Could be 'warmup', 'cooldown' etc.
        }
        try:
            feedback = self._feedback_generator.generate_feedback(performance_metrics, user_context)
            return feedback
        except Exception as e:
            print(f"Error generating AI feedback: {e}")
            return "AI coach is thinking... or maybe taking a coffee break."

    def end_session(self, final_metrics: Dict[str, Any]) -> None:
        """
        Ends the training session and logs the final metrics.

        Args:
            final_metrics: A dictionary containing the final performance metrics for the session.
        """
        session_id = f"session_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self._metrics_manager.add_training_session(self._user_id, session_id, final_metrics)
        print(f"Session ended. Metrics logged for user '{self._user_id}' with ID '{session_id}'.")