# Real-Time Eye Monitoring System

This project is a real-time eye monitoring system that uses a webcam to track a person's eyes and detect signs of drowsiness. It is built without the use of neural networks or pre-existing datasets, relying instead on deterministic, math-based detection from facial landmarks.

### https://www.linkedin.com/posts/pratul21_computervision-opencv-mediapipe-activity-7429056274744561664-Zd1V?utm_source=share&utm_medium=member_desktop&rcm=ACoAADlNG10BQj0pxLpcWe83XwyIUX5FNjSwHYI

## Features

*   **Real-Time Drowsiness Detection:** Monitors eye movements to detect signs of driver fatigue.
*   **Facial Landmark Detection:** Utilizes MediaPipe FaceLandmarker for accurate facial landmark tracking.
*   **Eye Aspect Ratio (EAR):** Calculates the EAR to determine eye openness.
*   **PERCLOS Measurement:** Computes the Percentage of Eye Closure over a time window.
*   **Configurable Parameters:** Easily tune parameters in the `config.py` file.
*   **Clean and Modular Code:** The project is organized into a clean, production-ready structure.

## How it Works

The system follows this pipeline:

**Camera → Face Landmarks → EAR Computation → State Machine → Alert**

It is designed for edge deployment, with a focus on a clean, modular, and efficient codebase.

## Project Structure

The project is organized into a clean, production-ready structure:

-   `main.py`: The main entry point of the application. It handles video capture, UI rendering, and user interaction.
-   `engine.py`: Contains the core `EyeMonitorEngine` class, which manages the state machine, calibration, and all detection logic (EAR, PERCLOS, blinks).
-   `config.py`: A centralized configuration file for all tunable parameters, such as timing, thresholds, and UI settings.
-   `utils.py`: A collection of helper classes and functions, including `calculate_ear`, `EMA` (Exponential Moving Average), and `PERCLOS` calculation.
-   `video.py`: A thread-safe class to grab frames from a video camera.
-   `requirements.txt`: A list of all Python dependencies.
-   `face_landmarker.task`: The pre-trained model file from MediaPipe used for face landmark detection.
-   `README.md`: This file.

## How to Run

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the application:**
    ```bash
    python main.py
    ```

Press 'q' or click the "END" button to exit the application.

## Configuration

The `config.py` file contains all the tunable parameters for the system. You can modify this file to adjust the system's behavior.

| Parameter                 | Description                                                                                             |
| ------------------------- | ------------------------------------------------------------------------------------------------------- |
| `CAMERA_INDEX`            | The index of the camera to use.                                                                         |
| `MIN_DETECTION_CONFIDENCE`| Minimum confidence value ([0.0, 1.0]) for the face detection to be considered successful.               |
| `MIN_TRACKING_CONFIDENCE` | Minimum confidence value ([0.0, 1.0]) for the face landmarks to be considered tracked successfully.     |
| `FULLSCREEN`              | Whether to display the window in fullscreen mode.                                                       |
| `CALIBRATION_DURATION_S`  | The duration of the calibration phase in seconds.                                                       |
| `CLOSED_EYES_ALERT_DURATION_S` | The duration of closed eyes required to trigger an alert in seconds.                                     |
| `PERCLOS_WINDOW_S`        | The time window for calculating PERCLOS in seconds.                                                     |
| `EAR_THRESHOLD_INITIAL`   | The initial value for the EAR threshold.                                                                |
| `BLINK_MAX_DURATION_S`    | The maximum duration of a blink in seconds.                                                             |
| `EAR_EMA_ALPHA`           | The alpha value for the Exponential Moving Average (EMA) filter for the EAR.                            |
| `LEFT_EYE_INDICES`        | The indices of the landmarks for the left eye.                                                          |
| `RIGHT_EYE_INDICES`       | The indices of the landmarks for the right eye.                                                         |

## Requirements

The `requirements.txt` file contains the following dependencies:

-   `numpy<2`
-   `opencv-python`
-   `mediapipe`
