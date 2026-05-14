import cv2
import numpy as np
from typing import List, Tuple, Union

def draw_line(frame: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    """
    Draws a line on the given video frame.

    Args:
        frame (np.ndarray): The video frame to draw on.
        p1 (Tuple[int, int]): The starting point (x, y) of the line.
        p2 (Tuple[int, int]): The ending point (x, y) of the line.
        color (Tuple[int, int, int]): The color of the line in BGR format (default is green).
        thickness (int): The thickness of the line (default is 2).
    """
    cv2.line(frame, p1, p2, color, thickness)

def draw_circle(frame: np.ndarray, center: Tuple[int, int], radius: int, color: Tuple[int, int, int] = (0, 255, 0), thickness: int = -1) -> None:
    """
    Draws a circle on the given video frame.

    Args:
        frame (np.ndarray): The video frame to draw on.
        center (Tuple[int, int]): The center (x, y) of the circle.
        radius (int): The radius of the circle.
        color (Tuple[int, int, int]): The color of the circle in BGR format (default is green).
        thickness (int): The thickness of the circle outline. If -1, the circle is filled (default is -1).
    """
    cv2.circle(frame, center, radius, color, thickness)

def draw_text(frame: np.ndarray, text: str, org: Tuple[int, int], font_scale: float = 0.8, color: Tuple[int, int, int] = (255, 255, 255), thickness: int = 2, font_face: int = cv2.FONT_HERSHEY_SIMPLEX) -> None:
    """
    Draws text on the given video frame.

    Args:
        frame (np.ndarray): The video frame to draw on.
        text (str): The text string to draw.
        org (Tuple[int, int]): The bottom-left corner of the text string in the image.
        font_scale (float): Font scale factor that is multiplied by the font-specific base size (default is 0.8).
        color (Tuple[int, int, int]): The color of the text in BGR format (default is white).
        thickness (int): The thickness of the text strokes (default is 2).
        font_face (int): Font type (default is cv2.FONT_HERSHEY_SIMPLEX).
    """
    cv2.putText(frame, text, org, font_face, font_scale, color, thickness, cv2.LINE_AA)

def draw_rectangle(frame: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    """
    Draws a rectangle on the given video frame.

    Args:
        frame (np.ndarray): The video frame to draw on.
        p1 (Tuple[int, int]): The top-left corner (x, y) of the rectangle.
        p2 (Tuple[int, int]): The bottom-right corner (x, y) of the rectangle.
        color (Tuple[int, int, int]): The color of the rectangle in BGR format (default is green).
        thickness (int): The thickness of the rectangle outline. If -1, the rectangle is filled (default is 2).
    """
    cv2.rectangle(frame, p1, p2, color, thickness)

def draw_polygon(frame: np.ndarray, points: List[Tuple[int, int]], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2, is_closed: bool = True) -> None:
    """
    Draws a polygon on the given video frame.

    Args:
        frame (np.ndarray): The video frame to draw on.
        points (List[Tuple[int, int]]): A list of (x, y) coordinates representing the polygon vertices.
        color (Tuple[int, int, int]): The color of the polygon in BGR format (default is green).
        thickness (int): The thickness of the polygon outline. If -1, the polygon is filled (default is 2).
        is_closed (bool): If True, the polygon is closed (the last vertex is connected to the first).
                          If False, an open polylines is drawn (default is True).
    """
    pts = np.array(points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], is_closed, color, thickness, cv2.LINE_AA)

def create_overlay_mask(frame_shape: Tuple[int, ...], color: Tuple[int, int, int] = (0, 255, 0), alpha: float = 0.3) -> np.ndarray:
    """
    Creates a transparent color overlay mask for a frame.

    Args:
        frame_shape (Tuple[int, ...]): The shape of the video frame (height, width, channels).
        color (Tuple[int, int, int]): The color of the overlay in BGR format (default is green).
        alpha (float): The transparency level of the overlay (0.0 to 1.0).

    Returns:
        np.ndarray: A color overlay mask with the specified transparency.
    """
    overlay = np.full(frame_shape, color, dtype=np.uint8)
    return overlay

def blend_overlays(background_frame: np.ndarray, foreground_overlay: np.ndarray, alpha: float) -> np.ndarray:
    """
    Blends a foreground overlay with a background frame using a specified alpha value.

    Args:
        background_frame (np.ndarray): The background video frame.
        foreground_overlay (np.ndarray): The foreground overlay to blend.
        alpha (float): The transparency level for the foreground overlay (0.0 to 1.0).

    Returns:
        np.ndarray: The blended frame.
    """
    return cv2.addWeighted(foreground_overlay, alpha, background_frame, 1 - alpha, 0)

def put_text_with_background(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 0.7,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    text_thickness: int = 2,
    padding: int = 5,
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX
) -> None:
    """
    Draws text on the given video frame with a solid background rectangle.

    Args:
        frame (np.ndarray): The video frame to draw on.
        text (str): The text string to draw.
        org (Tuple[int, int]): The bottom-left corner of the text string.
        font_scale (float): Font scale factor.
        text_color (Tuple[int, int, int]): The color of the text (BGR).
        bg_color (Tuple[int, int, int]): The color of the background rectangle (BGR).
        text_thickness (int): The thickness of the text strokes.
        padding (int): Padding around the text for the background rectangle.
        font_face (int): Font type.
    """
    (text_width, text_height), baseline = cv2.getTextSize(text, font_face, font_scale, text_thickness)

    x, y = org
    # Calculate background rectangle coordinates
    p1 = (x - padding, y - text_height - padding)
    p2 = (x + text_width + padding, y + baseline + padding)

    # Draw background rectangle
    cv2.rectangle(frame, p1, p2, bg_color, -1)

    # Draw text
    cv2.putText(frame, text, org, font_face, font_scale, text_color, text_thickness, cv2.LINE_AA)

if __name__ == "__main__":
    # This block demonstrates how to use the drawing utilities.
    # It creates a dummy frame and applies various drawing functions.

    # Create a blank black image (frame)
    width, height = 640, 480
    dummy_frame = np.zeros((height, width, 3), dtype=np.uint8)

    # --- Drawing examples ---

    # 1. Draw a line (green)
    draw_line(dummy_frame, (50, 50), (200, 150), color=(0, 255, 0), thickness=3)
    draw_line(dummy_frame, (200, 150), (50, 250), color=(0, 0, 255), thickness=2)

    # 2. Draw a filled circle (blue)
    draw_circle(dummy_frame, (320, 240), 50, color=(255, 0, 0), thickness=-1)
    # Draw an outlined circle (yellow)
    draw_circle(dummy_frame, (320, 240), 60, color=(0, 255, 255), thickness=2)

    # 3. Draw text (white)
    draw_text(dummy_frame, "Hello Fitness!", (50, 400), font_scale=1.2, color=(255, 255, 255), thickness=2)
    draw_text(dummy_frame, "Score: 123", (50, 440), font_scale=0.9, color=(0, 165, 255), thickness=1) # Orange

    # 4. Draw a rectangle (red outline)
    draw_rectangle(dummy_frame, (400, 50), (550, 120), color=(0, 0, 255), thickness=2)
    # Draw a filled rectangle (light blue)
    draw_rectangle(dummy_frame, (400, 150), (550, 220), color=(255, 255, 0), thickness=-1)

    # 5. Draw a polygon (pink)
    polygon_points = [(450, 300), (580, 320), (500, 400), (420, 350)]
    draw_polygon(dummy_frame, polygon_points, color=(255, 0, 255), thickness=3)

    # 6. Apply a semi-transparent green overlay
    overlay_mask = create_overlay_mask(dummy_frame.shape, color=(0, 255, 0), alpha=0.15)
    dummy_frame = blend_overlays(dummy_frame, overlay_mask, 0.15) # Alpha for blending function is foreground's alpha

    # 7. Draw text with a background (black background, red text)
    put_text_with_background(
        dummy_frame,
        "AI Coaching Feedback!",
        (250, 40),
        font_scale=0.7,
        text_color=(0, 0, 255),
        bg_color=(0, 0, 0),
        text_thickness=1,
        padding=8
    )
    put_text_with_background(
        dummy_frame,
        "Keep it up!",
        (250, 75),
        font_scale=0.6,
        text_color=(0, 255, 0),
        bg_color=(50, 50, 50),
        text_thickness=1,
        padding=5
    )


    # Display the result
    cv2.imshow("Drawing Utilities Demonstration", dummy_frame)
    cv2.waitKey(0) # Wait indefinitely for a key press
    cv2.destroyAllWindows()