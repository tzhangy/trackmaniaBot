import torch
import easyocr
from PIL import ImageGrab
import numpy as np
import cv2
import threading
import time
from collections import deque

class SpeedReader:
    """
    A class for reading and processing speed values from a game screen.

    This class uses OCR to extract speed values from a specified region of the screen,
    and giving both raw and smoothed speed readings.

    Args:
        left (int): Left coordinate of the screen region to capture.
        top (int): Top coordinate of the screen region to capture.
        right (int): Right coordinate of the screen region to capture.
        bottom (int): Bottom coordinate of the screen region to capture.
        update_interval (float, optional): Time interval between speed updates in seconds. Defaults to 0.1.
        smoothing_window (int, optional): Number of recent speed readings to consider for smoothing. Defaults to 5.
    """

    def __init__(self, left, top, right, bottom, update_interval=0.1, smoothing_window=5):
        self.region = (left, top, right, bottom)
        self.update_interval = update_interval
        self.current_speed = 0
        self.running = False
        self.thread = None
        self.speed_history = deque(maxlen=smoothing_window)
        
        use_gpu = torch.cuda.is_available()
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)
        
        if use_gpu:
            print(f"Using GPU for OCR. CUDA version: {torch.version.cuda}")
        else:
            print("GPU not available, using CPU for OCR")

    def start(self):
        """
        Start the speed reading thread.
        """
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def stop(self):
        """
        Stop the speed reading thread.
        """
        self.running = False
        if self.thread:
            self.thread.join()

    def _run(self):
        """
        Main loop for continuously updating the speed reading.
        """
        while self.running:
            try:
                self._update_speed()
            except Exception as e:
                print(f"Error in _update_speed: {e}")
            time.sleep(self.update_interval)

    def _preprocess_image(self, image):
        """
        Preprocess the captured image for better OCR accuracy.

        Args:
            image (PIL.Image.Image): The captured image.

        Returns:
            numpy.ndarray: The preprocessed image.
        """
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        contrast = clahe.apply(gray)
        _, thresh = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def _update_speed(self):
        """
        Capture the screen, process the image, and update the current speed.
        """
        screenshot = ImageGrab.grab(bbox=self.region)
        processed_image = self._preprocess_image(screenshot)
        results = self.reader.readtext(processed_image, allowlist='0123456789')
        
        if results:
            speed_str = ''.join([result[1] for result in results])
            try:
                speed = int(speed_str)
                if 0 <= speed <= 400: 
                    self.speed_history.append(speed)
                    self.current_speed = int(np.mean(self.speed_history))
            except ValueError:
                pass

    def get_raw_and_smoothed_speed(self):
        """
        Get both the raw (most recent) and smoothed speed readings.

        Returns:
            tuple: A tuple containing (raw_speed, smoothed_speed).
                   If no readings are available, returns (0, 0).
        """
        if self.speed_history:
            return self.speed_history[-1], self.current_speed
        return 0, 0

if __name__ == "__main__":
    left, top, right, bottom = 63, 95, 200, 162 
    
    speed_reader = SpeedReader(left, top, right, bottom)
    speed_reader.start()

    try:
        while True:
            raw_speed, smoothed_speed = speed_reader.get_raw_and_smoothed_speed()
            print(f"Raw speed: {raw_speed}, Smoothed speed: {smoothed_speed}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        speed_reader.stop()