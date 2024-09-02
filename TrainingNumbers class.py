import numpy as np
import cv2
import os
from PIL import ImageGrab

class ScreenCapture:
    def __init__(self, bbox, save_folder):
        self.bbox = bbox
        self.save_folder = save_folder

        # Ensure the save folder exists
        if not os.path.exists(self.save_folder):
            os.makedirs(self.save_folder)

    def capture_and_save(self, screenshot_num):
        # Capture the screen within the bbox
        screenshot = self._screenshot(self.bbox)

        # Convert BGR image to grayscale
        grayscale_image = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)

        # Save grayscale image
        save_path = os.path.join(self.save_folder, 'screenshot_' + str(screenshot_num) + '.png')
        self.save_image(grayscale_image, save_path)

    def _screenshot(self, bbox):
        # Actual screenshot capture using cv2
        screenshot = np.array(ImageGrab.grab(bbox))
        return screenshot

    def save_image(self, image, save_path):
        # Function to save image
        cv2.imwrite(save_path, image)


# Example usage:
if __name__ == "__main__":
    # Define the bounding box (left, top, width, height)
    bbox = (600, 400, 1000, 600)  # Adjust coordinates as needed

    # Define folder to save screenshots
    save_folder = 'TrainingNumbers'

    # Create instance of ScreenCapture
    screen_capture = ScreenCapture(bbox, save_folder)

    # Capture screenshot and save as grayscale image
    screenshot_num = 1
    screen_capture.capture_and_save(screenshot_num)