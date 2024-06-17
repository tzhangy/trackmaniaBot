from PIL import ImageGrab
import cv2
import numpy as np


def captureScreenshot():
    # Capture the current screen and convert the screenshot to a numpy array
    screenshot = np.array(ImageGrab.grab(bbox=(1,32,959,539)))
    return screenshot

def detectTrackBorders(image):
    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian Blur to reduce noise and improve edge detection
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    # Use Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)
    # Find contours from edges
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def findIntersection(contours, screen_center, direction):
    # Define the line start and end points based on direction
    if direction == 'left':
        line_start = screen_center
        line_end = (0, screen_center[1])
    elif direction == 'up-left':
        line_start = screen_center
        line_end = (0, 0)
    elif direction == 'up':
        line_start = screen_center
        line_end = (screen_center[0], 0)
    elif direction == 'up-right':
        line_start = screen_center
        line_end = (2 * screen_center[0], 0)
    elif direction == 'right':
        line_start = screen_center
        line_end = (2 * screen_center[0], screen_center[1])
    else:
        raise ValueError(f"Invalid direction: {direction}")

    # Check each contour for intersection with the defined line
    for contour in contours:
        for i in range(len(contour)):
            point1 = tuple(contour[i][0])
            point2 = tuple(contour[(i + 1) % len(contour)][0])
            if lineIntersects(point1, point2, line_start, line_end):
                intersection = lineIntersection(point1, point2, line_start, line_end)
                return intersection
    return None


def lineIntersects(p1, p2, q1, q2):
    # Helper function to check if two line segments intersect
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0]) # This uses gradients to check if A B C are counter-clockwise

    return ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2)


def lineIntersection(p1, p2, q1, q2):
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


def calculate_distance(point, screen_center):
    x, y = point
    distance = np.sqrt((x - screen_center[0]) ** 2 + (y - screen_center[1]) ** 2)
    return distance


def findDist():
    # Capture the screenshot
    screenshot = captureScreenshot()
    # Get the screen dimensions
    screen_height, screen_width, _ = screenshot.shape
    # Define the screen center
    screen_center = (screen_width // 2, 290)
    # Detect the track borders
    contours = detectTrackBorders(screenshot)

    directions = ['left', 'up-left', 'up', 'up-right', 'right']
    distances = {}

    # Find intersections in each direction
    for direction in directions:
        intersection = findIntersection(contours, screen_center, direction)
        if intersection:
            # Calculate the distance from the screen center to the intersection point
            distance = calculate_distance(intersection, screen_center)
            distances[direction] = distance
            print(direction, distance)

            # Display the image with the detected intersection and center for verification
            #cv2.circle(screenshot, tuple(map(int, intersection)), 5, (0, 255, 0), -1)
            #cv2.circle(screenshot, screen_center, 5, (0, 0, 255), -1)
            #cv2.line(screenshot, screen_center, tuple(map(int, intersection)), (255, 0, 0), 2)

    # Display the final image with all intersections
    #cv2.imshow('Detected Track Borders', screenshot)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()



