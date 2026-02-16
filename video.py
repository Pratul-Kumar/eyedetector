import cv2
import threading
import time
from typing import Optional

class VideoCapture:
    """
    A thread-safe class to grab frames from a video camera.
    
    This class starts a background thread to continuously read frames 
    from the camera. This prevents the main processing loop from being 
    blocked by I/O waits.
    """
    def __init__(self, camera_index: int, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open camera at index {camera_index}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.latest_frame: Optional[cv2.typing.MatLike] = None
        self.running = True
        
        # Start the background thread
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        """Internal method to run in the background thread."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # Could be a temporary issue, so we just continue
                time.sleep(0.01)
                continue
            self.latest_frame = frame

    def read(self) -> Optional[cv2.typing.MatLike]:
        """
        Returns the latest frame captured by the camera.
        
        Returns:
            Optional[cv2.typing.MatLike]: The latest frame, or None if no 
                                           frame has been captured yet.
        """
        return self.latest_frame

    def release(self):
        """
        Stops the background thread and releases the camera resource.
        """
        self.running = False
        self.thread.join()  # Wait for the thread to finish
        self.cap.release()
