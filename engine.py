import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from enum import Enum, auto

from config import Config
from utils import calculate_ear, EMA, PERCLOS

class EyeState(Enum):
    OPEN = auto()
    CLOSED = auto()
    BLINKING = auto()

class EyeMonitorEngine:
    """
    Manages the state and logic of the eye monitoring system.
    """
    def __init__(self, config: Config):
        self.config = config
        
        # --- State ---
        self.state = EyeState.OPEN
        self.ear_threshold = config.EAR_THRESHOLD_INITIAL
        self.is_calibrated = False
        
        # --- Timers ---
        self.eye_closed_start_time: float | None = None
        self.calibration_start_time: float | None = None
        
        # --- Data & Filters ---
        self.ear_ema = EMA(alpha=config.EAR_EMA_ALPHA)
        self.perclos_calculator = PERCLOS(window_duration_s=config.PERCLOS_WINDOW_S)
        self.calibration_ears = []
        
        # --- Blink Tracking ---
        self.blink_count = 0
        self.last_blink_time = 0
        
        # --- MediaPipe FaceLandmarker ---
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(base_options=base_options,
                                               output_face_blendshapes=True,
                                               output_facial_transformation_matrixes=True,
                                               num_faces=1)
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def get_landmarks(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        """Process a frame and return all facial landmarks."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        detection_result = self.face_landmarker.detect(mp_image)
        
        if not detection_result.face_landmarks:
            return None
        
        # Assuming one face
        face_landmarks = detection_result.face_landmarks[0]
        
        # Convert to numpy array of (x, y) coordinates
        h, w = frame_rgb.shape[:2]
        landmarks = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks])
        return landmarks

    def _update_state(self, current_time: float, ear: float):
        """The core state machine logic."""
        is_closed = ear < self.ear_threshold

        # Update PERCLOS with the current state
        self.perclos_calculator.update(current_time, is_closed)

        if is_closed:
            if self.state == EyeState.OPEN:
                # Transition from OPEN to CLOSED
                self.state = EyeState.CLOSED
                self.eye_closed_start_time = current_time
        else: # Eyes are open
            if self.state == EyeState.CLOSED:
                # Transition from CLOSED to OPEN
                closed_duration = current_time - self.eye_closed_start_time
                if closed_duration < self.config.BLINK_MAX_DURATION_S:
                    # This was a blink
                    self.blink_count += 1
                # Reset state to OPEN regardless
                self.state = EyeState.OPEN
                self.eye_closed_start_time = None

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a single video frame to update the eye state.
        
        Returns a dictionary with all relevant metrics.
        """
        current_time = time.time()
        
        # --- Calibration Phase ---
        if not self.is_calibrated:
            if self.calibration_start_time is None:
                self.calibration_start_time = current_time
            
            if (current_time - self.calibration_start_time) < self.config.CALIBRATION_DURATION_S:
                # Still calibrating
                landmarks = self.get_landmarks(frame)
                if landmarks is not None:
                    left_ear = calculate_ear(landmarks[list(self.config.LEFT_EYE_INDICES)])
                    right_ear = calculate_ear(landmarks[list(self.config.RIGHT_EYE_INDICES)])
                    avg_ear = (left_ear + right_ear) / 2.0
                    self.calibration_ears.append(avg_ear)
                return {"status": "calibrating"}
            else:
                # Finalize calibration
                if not self.calibration_ears:
                     # Stay with default if no eyes were detected
                    pass
                else:
                    # Set threshold to a percentage of the average EAR during calibration
                    avg_calib_ear = np.mean(self.calibration_ears)
                    self.ear_threshold = avg_calib_ear * 0.75 # 75% of average open EAR
                self.is_calibrated = True
                # Use the calibrated threshold for the EMA's initial value
                self.ear_ema = EMA(self.config.EAR_EMA_ALPHA, self.ear_threshold)
                return {"status": "calibration_complete", "ear_threshold": self.ear_threshold}

        # --- Normal Operation ---
        landmarks = self.get_landmarks(frame)
        if landmarks is None:
            # If no face is detected, assume eyes might be closed
            # This is a fail-safe.
            self._update_state(current_time, ear=0.0)
            return {"status": "no_face_detected"}

        left_ear = calculate_ear(landmarks[list(self.config.LEFT_EYE_INDICES)])
        right_ear = calculate_ear(landmarks[list(self.config.RIGHT_EYE_INDICES)])
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Smooth the EAR value
        smoothed_ear = self.ear_ema.update(avg_ear)
        
        # Update the state machine
        self._update_state(current_time, smoothed_ear)
        
        # --- Alerting Logic ---
        alert = False
        closed_duration = 0.0
        if self.state == EyeState.CLOSED:
            closed_duration = current_time - self.eye_closed_start_time
            if closed_duration > self.config.CLOSED_EYES_ALERT_DURATION_S:
                alert = True

        return {
            "status": "tracking",
            "ear": smoothed_ear,
            "ear_threshold": self.ear_threshold,
            "state": self.state,
            "closed_duration": closed_duration,
            "blink_count": self.blink_count,
            "perclos": self.perclos_calculator.calculate(),
            "alert": alert
        }
    
    def release(self):
        """Release resources."""
        self.face_landmarker.close()