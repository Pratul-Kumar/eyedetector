from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    """Configuration class for the eye monitoring system."""

    # --- Camera and Face Mesh ---
    CAMERA_INDEX: int = 0
    MIN_DETECTION_CONFIDENCE: float = 0.5
    MIN_TRACKING_CONFIDENCE: float = 0.5
    FULLSCREEN: bool = True

    # --- Timing (frame rate independent) ---
    CALIBRATION_DURATION_S: float = 5.0
    CLOSED_EYES_ALERT_DURATION_S: float = 2.0
    PERCLOS_WINDOW_S: float = 60.0

    # --- Eye State & Blink Detection ---
    EAR_THRESHOLD_INITIAL: float = 0.2
    BLINK_MAX_DURATION_S: float = 0.5

    # --- EMA Smoothing ---
    EAR_EMA_ALPHA: float = 0.5

    # --- Landmark Indices (MediaPipe FaceMesh) ---
    LEFT_EYE_INDICES: tuple = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_INDICES: tuple = (362, 385, 387, 263, 373, 380)

    # --- UI & Display ---
    WINDOW_NAME: str = "Eye Monitor"
    FONT: int = 0  # FONT_HERSHEY_SIMPLEX
    FONT_SCALE: float = 0.7
    LINE_COLOR: tuple = (0, 255, 0)
    TEXT_COLOR: tuple = (0, 0, 0)
    THICKNESS: int = 2

    # --- End Button ---
    END_BUTTON_RECT: tuple = (500, 420, 120, 40)
    END_BUTTON_TEXT: str = "END"
    END_BUTTON_COLOR: tuple = (0, 0, 255)  # Red
    END_BUTTON_TEXT_COLOR: tuple = (255, 255, 255)  # White