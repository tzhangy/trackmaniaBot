import numpy as np
import cv2
from PIL import ImageGrab

class TrackAnalyzer:
    """
    A class for analyzing track borders in racing games or similar applications.
    """

    def __init__(self):
        """
        Initialize the TrackAnalyzer.
        """
        self.screen_center = None

    def capture_screenshot(self):
        """
        Capture the current screen.

        Returns:
            numpy.ndarray: The screenshot as a numpy array.
        """
        screenshot = np.array(ImageGrab.grab(bbox=(1, 32, 959, 539)))
        return screenshot

    def detect_track_borders(self, image):
        """
        Detect track borders in the given image and smooth out the contours.

        Args:
            image (numpy.ndarray): The input image.

        Returns:
            list: A list of smoothed contours representing the track borders.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Smooth out the contours using approxPolyDP
        smoothed_contours = []
        for contour in contours:
            # Approximate the contour to reduce the number of points and smooth it
            epsilon = 0.002 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            smoothed_contours.append(approx)
        
        return smoothed_contours

    def find_intersection(self, contours, direction):
        """
        Find the intersection of a line from the screen center in the given direction with the track borders.
        If no intersection is found for 'left' or 'right', set it to the intersection with the border of the image.

        Args:
            contours (list): A list of contours representing the track borders.
            direction (str): The direction to check for intersection.

        Returns:
            tuple: The coordinates of the intersection point.
        """
        # Define the line start and end points based on direction
        if direction == 'left':
            line_end = (0, self.screen_center[1] - 25)  # 25 pixels up
        elif direction == 'left-up-left':
            line_end = (0, self.screen_center[1] // 2)
        elif direction == 'up-left':
            line_end = (0, 0)
        elif direction == 'up-left-up':
            line_end = (self.screen_center[0] // 2, 0)
        elif direction == 'up':
            line_end = (self.screen_center[0], 0)
        elif direction == 'up-up-right':
            line_end = (self.screen_center[0] * 3 // 2, 0)
        elif direction == 'up-right':
            line_end = (self.screen_center[0] * 2, 0)
        elif direction == 'up-right-right':
            line_end = (self.screen_center[0] * 2, self.screen_center[1] // 2)
        elif direction == 'right':
            line_end = (self.screen_center[0] * 2, self.screen_center[1] - 25)  # 25 pixels up
        else:
            raise ValueError(f"Invalid direction: {direction}")

        line_start = self.screen_center

        # Check each contour for intersection with the defined line
        for contour in contours:
            for i in range(len(contour)):
                point1 = tuple(contour[i][0])
                point2 = tuple(contour[(i + 1) % len(contour)][0])
                if self.line_intersects(point1, point2, line_start, line_end):
                    intersection = self.line_intersection(point1, point2, line_start, line_end)
                    return intersection

        # If no intersection is found for 'left' or 'right', set it to the border of the image
        if direction == 'left':
            return (0, self.screen_center[1] - 25)
        elif direction == 'right':
            return (self.screen_center[0] * 2, self.screen_center[1] - 25)
        else:
            return None

    def line_intersects(self, p1, p2, q1, q2):
        """
        Check if two line segments intersect.

        Args:
            p1, p2 (tuple): The endpoints of the first line segment.
            q1, q2 (tuple): The endpoints of the second line segment.

        Returns:
            bool: True if the line segments intersect, False otherwise.
        """
        # Helper function to check if two line segments intersect
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0]) # This uses gradients to check if A B C are counter-clockwise

        return ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2)

    def line_intersection(self, p1, p2, q1, q2):
        """
        Find the intersection point of two line segments.

        Args:
            p1, p2 (tuple): The endpoints of the first line segment.
            q1, q2 (tuple): The endpoints of the second line segment.

        Returns:
            tuple: The coordinates of the intersection point.

        Raises:
            Exception: If the lines do not intersect.
        """
        # Helper function to find intersection point of two line segments
        def det(a, b):
            return a[0] * b[1] - a[1] * b[0]

        xdiff = (p1[0] - p2[0], q1[0] - q2[0])
        ydiff = (p1[1] - p2[1], q1[1] - q2[1])

        div = det(xdiff, ydiff)
        if div == 0:
            raise Exception('lines do not intersect')

        d = (det(p1, p2), det(q1, q2))
        x = det(d, xdiff) / div
        y = det(d, ydiff) / div
        return x, y

    def calculate_distance(self, point):
        """
        Calculate the distance between a point and the screen center.

        Args:
            point (tuple): The coordinates of the point.

        Returns:
            float: The distance between the point and the screen center.
        """
        x, y = point
        distance = np.sqrt((x - self.screen_center[0]) ** 2 + (y - self.screen_center[1]) ** 2)
        return distance

    def find_distances(self):
        """
        Find and visualize the distances from the screen center to track borders in multiple directions.

        Returns:
            dict: A dictionary containing the distances for each direction.
        """
        # Capture the screenshot
        screenshot = self.capture_screenshot()
        # Get the screen dimensions
        screen_height, screen_width, _ = screenshot.shape
        # Define the screen center
        self.screen_center = (screen_width // 2, 290)
        # Detect the track borders
        contours = self.detect_track_borders(screenshot)

        directions = [
            'left', 'left-up-left', 'up-left', 'up-left-up', 
            'up', 'up-up-right', 'up-right', 'up-right-right', 
            'right'
        ]
        distances = {}

        # Find intersections in each direction
        for direction in directions:
            intersection = self.find_intersection(contours, direction)
            if intersection:
                # Calculate the distance from the screen center to the intersection point
                distance = self.calculate_distance(intersection)
                distances[direction] = distance
                print(f"{direction}: {distance:.2f}")

                # Optionally, display the image with the detected intersection and center for verification
                cv2.circle(screenshot, tuple(map(int, intersection)), 5, (0, 255, 0), -1)
                cv2.line(screenshot, self.screen_center, tuple(map(int, intersection)), (255, 0, 0), 2)

        # Display the final image with all intersections
        # cv2.circle(screenshot, self.screen_center, 5, (0, 0, 255), -1)
        # cv2.imshow('Detected Track Borders', screenshot)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        return distances

# Create an instance of the TrackAnalyzer class
track_analyzer = TrackAnalyzer()
# Call the method to find distances
track_analyzer.find_distances()