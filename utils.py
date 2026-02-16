import numpy as np
from collections import deque
from typing import List, Tuple

def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Computes the Eye Aspect Ratio (EAR) for a single eye.
    
    The EAR is the ratio of the height of the eye to its width. It is a 
    good indicator of the eye's openness.
    
    Args:
        eye_landmarks (np.ndarray): A (6, 2) array of the x, y coordinates 
                                     of the 6 eye landmarks.
    
    Returns:
        float: The computed EAR value.
    """
    # Vertical distances
    v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    
    # Horizontal distance
    h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    
    # EAR calculation
    ear = (v1 + v2) / (2.0 * h)
    
    return ear

class EMA:
    """Exponential Moving Average filter."""
    def __init__(self, alpha: float, initial_value: float = 0.0):
        self.alpha = alpha
        self.value = initial_value

    def update(self, new_value: float) -> float:
        """Update the EMA with a new value."""
        self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value

class PERCLOS:
    """
    Computes the Percentage of Eye Closure (PERCLOS).
    
    PERCLOS is defined as the proportion of time the eyes are closed 
    over a specified time window.
    """
    def __init__(self, window_duration_s: float):
        self.window_duration_s = window_duration_s
        # Each entry is a tuple of (timestamp, is_closed)
        self.events: deque[Tuple[float, bool]] = deque()

    def update(self, timestamp: float, is_closed: bool):
        """Add a new eye state event."""
        self.events.append((timestamp, is_closed))
        self._prune(timestamp)

    def _prune(self, current_timestamp: float):
        """Remove events that are outside the time window."""
        while self.events:
            if current_timestamp - self.events[0][0] > self.window_duration_s:
                self.events.popleft()
            else:
                break
    
    def calculate(self) -> float:
        """
        Calculate the PERCLOS value.
        
        Returns:
            float: PERCLOS value between 0.0 and 1.0, or 0.0 if no events.
        """
        if not self.events or len(self.events) < 2:
            return 0.0

        closed_duration = 0.0
        # Iterate through pairs of consecutive events to find closed durations
        for i in range(len(self.events) - 1):
            # If the eye was closed leading up to the next event
            if self.events[i][1]:
                # Time delta between this event and the next one
                dt = self.events[i+1][0] - self.events[i][0]
                closed_duration += dt
        
        total_duration = self.events[-1][0] - self.events[0][0]

        if total_duration > 0:
            return closed_duration / total_duration
        
        return 0.0