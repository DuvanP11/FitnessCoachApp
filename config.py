import os

class Config:
    """
    Stores application configuration settings for the Fitness AI Coach.

    Includes AI API keys, computer vision model parameters, display options,
    and various operational thresholds.
    """

    # --- AI Settings (Claude) ---
    CLAUDE_API_KEY: str = os.getenv("CLAUDE_API_KEY", "YOUR_CLAUDE_API_KEY_HERE")
    """API key for accessing the Claude AI service. Loaded from environment variable 'CLAUDE_API_KEY'."""
    CLAUDE_MODEL_NAME: str = os.getenv("CLAUDE_MODEL_NAME", "claude-3-5-haiku-20241022")
    """The specific Claude AI model to use for generating feedback. Override with env var CLAUDE_MODEL_NAME."""
    CLAUDE_TEMPERATURE: float = 0.7
    """Controls the randomness of the AI's output. Lower values produce more deterministic responses."""
    CLAUDE_MAX_TOKENS: int = 500
    """Maximum number of tokens for the AI's response."""
    CLAUDE_SYSTEM_PROMPT: str = (
        "You are a fitness coach. Provide encouraging and playfully mocking feedback "
        "based on performance metrics. Keep responses concise and engaging."
    )
    """Initial system prompt to set the persona for the Claude AI."""

    # --- Computer Vision Settings ---
    CV_MODEL_TYPE: str = "mediapipe_pose"
    """Type of computer vision model used for pose estimation (e.g., 'mediapipe_pose')."""
    CV_MODEL_COMPLEXITY: int = 1
    """Complexity of the pose estimation model (e.g., 0, 1, 2 for MediaPipe)."""
    CV_DETECTION_CONFIDENCE: float = 0.5
    """Minimum confidence threshold for detecting a person in the frame."""
    CV_TRACKING_CONFIDENCE: float = 0.5
    """Minimum confidence threshold for tracking detected body landmarks."""
    CV_INPUT_RESOLUTION_WIDTH: int = 640
    """Width to which video frames are resized for CV model processing."""
    CV_INPUT_RESOLUTION_HEIGHT: int = 480
    """Height to which video frames are resized for CV model processing."""

    # --- Display Settings (OpenCV) ---
    DISPLAY_WINDOW_TITLE: str = "Fitness AI Coach"
    """Title of the application's display window."""
    DISPLAY_WIDTH: int = 1280
    """Width of the main application display window."""
    DISPLAY_HEIGHT: int = 720
    """Height of the main application display window."""
    DISPLAY_FPS: int = 30
    """Target frames per second for video processing and display."""

    COLOR_PRIMARY_LINE: tuple[int, int, int] = (0, 255, 0)  # Green (B, G, R)
    """Color for primary visual overlays (e.g., correct posture lines)."""
    COLOR_SECONDARY_LINE: tuple[int, int, int] = (0, 0, 255)  # Red (B, G, R)
    """Color for secondary visual overlays (e.g., incorrect posture indicators)."""
    COLOR_TEXT: tuple[int, int, int] = (255, 255, 255)  # White (B, G, R)
    """Color for display text."""
    COLOR_BACKGROUND_TEXT: tuple[int, int, int] = (0, 0, 0)  # Black (B, G, R)
    """Background color for text to improve readability."""

    FONT_FACE: int = 0  # Corresponds to cv2.FONT_HERSHEY_SIMPLEX
    """Font type for text rendering."""
    FONT_SCALE: float = 0.7
    """Scale factor for font size."""
    FONT_THICKNESS: int = 2
    """Thickness of font strokes."""
    LINE_THICKNESS: int = 2
    """Thickness of lines drawn on the display."""

    # --- Camera Settings ---
    CAMERA_INDEX: int = 0
    """Index of the webcam to use (0 for default, 1 for external, etc.)."""
    CAMERA_WIDTH: int = 1280
    """Desired width for the camera capture."""
    CAMERA_HEIGHT: int = 720
    """Desired height for the camera capture."""

    # --- Performance Metrics Settings ---
    METRICS_HISTORY_LENGTH: int = 60
    """Number of recent data points (e.g., frames or seconds) to keep for analysis."""
    METRICS_SAVE_INTERVAL_SECONDS: int = 300
    """Frequency (in seconds) at which user metrics are saved to disk."""
    METRICS_FILE_PATH: str = "data/user_metrics.json"
    """Path to the file where user performance metrics are stored."""

    # --- Exercise Specific Settings (Examples) ---
    SQUAT_MIN_KNEE_ANGLE: float = 80.0
    """Minimum knee angle (in degrees) considered for a valid squat."""
    SQUAT_MAX_KNEE_ANGLE: float = 170.0
    """Maximum knee angle (in degrees) for a standing position in a squat."""
    PUSHUP_MIN_ELBOW_ANGLE: float = 90.0
    """Minimum elbow angle (in degrees) considered for a valid push-up descent."""
    PUSHUP_MAX_ELBOW_ANGLE: float = 160.0
    """Maximum elbow angle (in degrees) for an extended position in a push-up."""
    REP_COOLDOWN_SECONDS: float = 1.0
    """Minimum time (in seconds) between detecting valid repetitions for an exercise."""