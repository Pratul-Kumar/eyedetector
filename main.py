import cv2
import numpy as np

from config import Config
from video import VideoCapture
from engine import EyeMonitorEngine, EyeState

def draw_ui(frame: np.ndarray, results: dict, config: Config):
    """Draws the monitoring results onto the frame."""
    
    # Draw the end button
    x, y, w, h = config.END_BUTTON_RECT
    cv2.rectangle(frame, (x, y), (x + w, y + h), config.END_BUTTON_COLOR, -1)
    cv2.putText(frame, config.END_BUTTON_TEXT, (x + 10, y + 30), config.FONT, 
                config.FONT_SCALE, config.END_BUTTON_TEXT_COLOR, config.THICKNESS)

    status = results.get("status", "...")
    
    if status == "calibrating":
        text = "Calibrating... Look straight ahead."
        cv2.putText(frame, text, (10, 30), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)
        return
        
    if status == "calibration_complete":
        text = f"Calibration Complete! Threshold: {results.get('ear_threshold', 0):.2f}"
        cv2.putText(frame, text, (10, 30), config.FONT, config.FONT_SCALE, config.LINE_COLOR, config.THICKNESS)
        return

    if status == "no_face_detected":
        text = "No face detected."
        cv2.putText(frame, text, (10, 30), config.FONT, config.FONT_SCALE, (0, 0, 255), config.THICKNESS)
        return

    # --- Display during normal tracking ---
    ear = results.get("ear", 0.0)
    state = results.get("state", EyeState.OPEN)
    blink_count = results.get("blink_count", 0)
    closed_duration = results.get("closed_duration", 0.0)
    perclos = results.get("perclos", 0.0)
    alert = results.get("alert", False)

    # State and EAR
    cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)
    cv2.putText(frame, f"State: {state.name}", (10, 60), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)
    
    # Metrics
    cv2.putText(frame, f"Blinks: {blink_count}", (10, 90), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)
    cv2.putText(frame, f"PERCLOS: {perclos:.2f}", (10, 120), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)

    # Alert for prolonged closure
    if alert:
        cv2.putText(frame, f"ALERT! Eyes closed for {closed_duration:.1f}s", (10, 180), config.FONT, 1.0, (0, 0, 255), config.THICKNESS + 1)
    else:
        cv2.putText(frame, f"Closed: {closed_duration:.1f}s", (10, 150), config.FONT, config.FONT_SCALE, config.TEXT_COLOR, config.THICKNESS)

def main():
    """Main function to run the eye monitoring system."""
    config = Config()
    video_capture = VideoCapture(camera_index=config.CAMERA_INDEX)
    engine = EyeMonitorEngine(config)
    
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    # --- Mouse callback for the end button ---
    exit_flag = [False] # Use a list to make it mutable within the callback
    def handle_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            bx, by, bw, bh = config.END_BUTTON_RECT
            if bx <= x <= bx + bw and by <= y <= by + bh:
                exit_flag[0] = True

    cv2.setMouseCallback(config.WINDOW_NAME, handle_mouse_click)

    try:
        while not exit_flag[0]:
            frame = video_capture.read()
            if frame is None:
                continue

            # --- Processing ---
            # Convert to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = engine.process_frame(frame_rgb)
            
            # --- Visualization ---
            draw_ui(frame, results, config)
            
            cv2.imshow(config.WINDOW_NAME, frame)
            
            # --- Exit condition (keep 'q' as an alternative) ---
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        print("Releasing resources...")
        video_capture.release()
        engine.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()