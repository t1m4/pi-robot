import asyncio
from datetime import datetime
import gpiozero
import json
from aiohttp.client_exceptions import ClientConnectionResetError
from aiohttp.web_runner import GracefulExit
import threading
import time
import os

import cv2
import numpy as np
from aiohttp import web
import logging
import html
from pathlib import Path
import ssl

logging.basicConfig(
    format='[%(asctime)s] %(name)s:%(lineno)d - %(message)s',
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), 'templates')

def load_template(filename, replacements):
    """Load HTML template and replace placeholders"""
    template_path = os.path.join(TEMPLATE_DIR, filename)
    with open(template_path, 'r', encoding='utf-8') as f:
        template = f.read()
    
    for key, value in replacements.items():
        safe_value = html.escape(str(value))
        template = template.replace(f'{{{key}}}', safe_value)
    
    return template

# ==================== CAMERA SETUP ====================
detection_mode = "manual" # none(for local), manual, ball, aruco, face
is_local = False
# NOTE picamera2 only works in installed pi
try:
    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder
    from picamera2.outputs import FileOutput
except ImportError:
    is_local = True
    detection_mode = None
image_width = 800
image_height = 600
frame_rate = 30
sleep_time = 1 / frame_rate
def configure_camera():
    picam2.stop()
    config = picam2.create_video_configuration(
        main={"size": (image_width, image_height), "format": "RGB888"},
        controls={"FrameRate": frame_rate}
    )
    picam2.configure(config)
    picam2.start()

if detection_mode:
    picam2 = Picamera2()
    configure_camera()
    time.sleep(2)  # Camera warm-up

# Use your existing MEDIA_DIR or create captures subfolder
MEDIA_DIR = os.path.join(os.path.dirname(__file__), 'media')
os.makedirs(MEDIA_DIR, exist_ok=True)

# Camera capture state
capture_lock = threading.Lock()
recording = False
current_video_path = None
video_encoder = None
video_output = None


# ==================== IMAGE PARAMETERS ====================
minimum_area = 250
maximum_area = 100000

# ==================== ROBOT PARAMETERS ====================
forward_speed = 0.7
turn_speed = 0.7

# ==================== COLOR DETECTION ====================
hue_min = 40
hue_max = 80
sat_min = 100
sat_max = 255
val_min = 30
val_max = 255
lower_color = np.array([hue_min, sat_min, val_min])
upper_color = np.array([hue_max, sat_max, val_max])
settings_lock = threading.Lock()


# Distance params
distance_enabled = False if is_local else True  # Can be toggled in settings
if distance_enabled:
    trigger = gpiozero.OutputDevice(23)
    echo = gpiozero.DigitalInputDevice(24)
current_distance = None
distance_threshold = 40  # cm - stop if closer than this

def get_distance():
    trigger.on()
    time.sleep(0.00001)
    trigger.off()   
    while not echo.is_active:
        pulse_start = time.time()
    while echo.is_active:
        pulse_end = time.time()
    pulse_duration = pulse_end - pulse_start
    distance = 34300 * (pulse_duration/2)
    round_distance = round(distance,1)
    return(round_distance)

def distance_sensing_thread():
    """Background thread for continuous distance monitoring"""
    global current_distance
    logger.info("📏 Distance sensor started")
    
    while True:
        if distance_enabled:
            try:
                dist = get_distance()
                current_distance = dist
                logger.debug(f"📏 Distance: {dist}cm")
            except Exception as e:
                logger.error(f"❌ Distance sensor error: {e}")
                current_distance = None
        else:
            current_distance = None
        time.sleep(0.08)  # 10 Hz sampling

def is_path_not_clear():
    """Check if path ahead is clear based on distance sensor"""
    # If sensor disabled or no reading, allow movement
    if not distance_enabled or current_distance is None:
        return False
    # Check if distance is safe
    return current_distance < distance_threshold

# ==================== SIMULATED ROBOT ====================
class RobotController:
    def __init__(self):
        self.speed = 0.5
        self.is_real = False if is_local else True
        self.actual_robot = None
        if self.is_real:
            self.actual_robot = gpiozero.Robot(left=(17,18), right=(27,22))
        
    def forward(self, speed=None, *args):
        if is_path_not_clear():
            self.stop()
            return
        speed = speed or self.speed
        logger.info(f"🤖 FORWARD at {speed*100:.0f}%")
        if self.is_real:
            self.actual_robot.forward(speed)
 
    def backward(self, speed=None, *args):
        speed = speed or self.speed
        logger.debug(f"🤖 BACKWARD at {speed*100:.0f}%")
        if self.is_real:
            self.actual_robot.backward(speed)
        
    def left(self, speed=None, *args):
        if is_path_not_clear():
            self.stop()
            return
        speed = speed or self.speed
        logger.debug(f"🤖 LEFT at {speed*100:.0f}%")
        if self.is_real:
            self.actual_robot.forward(speed, curve_left=0.5)
        
    def right(self, speed=None, *args):
        if is_path_not_clear():
            self.stop()
            return
        speed = speed or self.speed
        logger.debug(f"🤖 RIGHT at {speed*100:.0f}%")
        if self.is_real:
            self.actual_robot.forward(speed, curve_right=0.5)
        
    def stop(self, *args):
        logger.debug("🤖 STOP")
        if self.is_real:
            self.actual_robot.stop()
        
    def set_speed(self, speed, *args):
        self.speed = max(0.1, min(1.0, speed))
        logger.debug(f"⚙️ Speed set to {self.speed*100:.0f}%")

        
    def left_forward(self, speed=1.0, left_curve=0.0, right_curve=0.0, *args):
        if is_path_not_clear():
            logger.debug("Distance stop")
            self.stop()
            return
        speed = speed or self.speed
        logger.debug(f"Left forward: speed={speed:.2f}, motors L={left_curve:.2f} R={right_curve:.2f}")
        if self.is_real:
            self.actual_robot.forward(speed, curve_left=left_curve, curve_right=right_curve)

    def right_forward(self, speed=1.0, left_curve=0.0, right_curve=0.0, *args):
        if is_path_not_clear():
            logger.debug("Distance stop")
            self.stop()
            return
        speed = speed or self.speed
        logger.debug(f"Right forward: speed={speed:.2f}, motors L={left_curve:.2f} R={right_curve:.2f}")
        if self.is_real:
            self.actual_robot.forward(speed, curve_left=left_curve, curve_right=right_curve)

    def left_backward(self, speed=1.0, left_curve=0.0, right_curve=0.0, *args):
        speed = speed or self.speed
        logger.debug(f"Left backward: speed={speed:.2f}, motors L={left_curve:.2f} R={right_curve:.2f}")
        if self.is_real:
            self.actual_robot.backward(speed, curve_left=left_curve, curve_right=right_curve)

    def right_backward(self, speed=1.0, left_curve=0.0, right_curve=0.0, *args):
        speed = speed or self.speed
        logger.debug(f"Right backward: speed={speed:.2f}, motors L={left_curve:.2f} R={right_curve:.2f}")
        if self.is_real:
            self.actual_robot.backward(speed, curve_left=left_curve, curve_right=right_curve)

robot = RobotController()

# ==================== FRAME MANAGEMENT ====================
current_frame = None
current_frame_with_contour = None
current_mask = None

# ==================== CONNECTION TRACKING ====================
active_connections = []
connection_lock = threading.Lock()

# ==================== BALL DETECTION & PROCESSING ====================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_detector.empty():
    raise RuntimeError("Failed to load Haar cascade")
faces_lores = []
faces_lock = threading.Lock()

def process_faces_lores():
    global faces_lores

    (w1, h1) = picam2.stream_configuration("lores")["size"]
    stride = picam2.stream_configuration("lores")["stride"]

    while True:
        buffer = picam2.capture_buffer("lores")
        gray = buffer[:stride * h1].reshape((h1, stride))

        detected_faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(40, 40)
        )
        print("faces", len(detected_faces))

        with faces_lock:
            faces_lores = detected_faces

        time.sleep(0.15)  # ~6–7 FPS


# ArUco detector setup
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
target_aruco_id = None

def process_frames():
    """Background thread for ball detection and frame processing"""
    global current_frame, current_frame_with_contour, current_mask
    
    logger.info("🎯 Ball detection started")
    
    while True:
        with settings_lock:
            center_image_x = image_width / 2
            min_area = minimum_area
            max_area = maximum_area
            lower = lower_color.copy()
            upper = upper_color.copy()
            mode = detection_mode
            target_id = target_aruco_id
        # with faces_lock:
        #     faces_copy = list(faces_lores)
        # Capture frame from Picamera2

        image = picam2.capture_array()
        initial_image = image.copy()
        color_mask = None

        # detech faces 2
        # (w1, h1) = picam2.stream_configuration("lores")["size"]
        # scale_x = image_width / w1
        # scale_y = image_height / h1
        #
        # for (x, y, w, h) in faces_copy:
        #     x = int(x * scale_x)
        #     y = int(y * scale_y)
        #     w = int(w * scale_x)
        #     h = int(h * scale_y)
        #
        #     cv2.rectangle(
        #         initial_image,
        #         (x, y),
        #         (x + w, y + h),
        #         (255, 0, 0),
        #         2
        #     )

        # detech faces 1
        # # Convert to grayscale
        # gray = cv2.cvtColor(initial_image, cv2.COLOR_RGB2GRAY)
        #
        # # Detect faces
        # # faces = face_detector.detectMultiScale(
        # #     gray,
        # #     scaleFactor=1.1,
        # #     minNeighbors=5,
        # #     minSize=(30, 30)
        # # )
        # faces = face_detector.detectMultiScale(gray, 1.1, 3)
        #
        # # Draw rectangles
        # print("FACES", len(faces))
        # for (x, y, w, h) in faces:
        #     print(x, y, w, h)
        #     # cv2.rectangle(
        #     #     initial_image,
        #     #     (x, y),
        #     #     (x + w, y + h),
        #     #     (0, 255, 0),
        #     #     2
        #     # )
        #     cv2.rectangle(initial_image, (x, y), (x + w, y + h), (255, 0, 255), 2)  # Purple
        #     cv2.putText(initial_image, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
        #                0.5, (255, 0, 255), 2)

        # Convert RGB to BGR for OpenCV
        # image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
        # Find largest contour
        ball_location = None
        object_area = 0
        object_x = 0
        object_y = 0

        if mode == 'ball':
            # Convert to HSV and create mask
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            color_mask = cv2.inRange(hsv, lower, upper)
            # Find contours
            contours, hierarchy = cv2.findContours(color_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                found_area = width * height
                center_x = x + (width / 2)
                center_y = y + (height / 2)
                if object_area < found_area:
                    object_area = found_area
                    object_x = center_x
                    object_y = center_y
                # Draw rectangle around detected object
                cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
        
            if object_area > 0:
                # Draw crosshair on detected ball
                ball_location = [object_area, object_x, object_y]
                cv2.circle(image, (int(object_x), int(object_y)), 5, (0, 0, 255), -1)
                cv2.circle(image, (int(object_x), int(object_y)), 15, (0, 0, 255), 2)
            # Add info
            cv2.putText(image, f"Mode: BALL | Contours: {len(contours)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        elif mode == 'aruco':
            # ArUco marker detection
            color_mask = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            corners, ids, rejected = aruco_detector.detectMarkers(color_mask)
            
            if ids is not None:
                # Draw all detected markers
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
                
                # Find target marker
                for i, marker_id in enumerate(ids):
                    # Follow specific ID or any marker
                    if target_id is None or marker_id[0] == target_id:
                        # Get marker corners
                        corner = corners[i][0]
                        
                        # Calculate center
                        object_x = int(corner[:, 0].mean())
                        object_y = int(corner[:, 1].mean())
                        
                        # Calculate area (marker size)
                        width = int(corner[:, 0].max() - corner[:, 0].min())
                        height = int(corner[:, 1].max() - corner[:, 1].min())
                        object_area = width * height
                        
                        ball_location = [object_area, object_x, object_y]
                        
                        # Draw crosshair
                        cv2.circle(image, (object_x, object_y), 5, (255, 0, 255), -1)
                        cv2.circle(image, (object_x, object_y), 20, (255, 0, 255), 3)
                        
                        # Draw marker info
                        cv2.putText(image, f"ID: {marker_id[0]}", 
                                   (object_x - 30, object_y - 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                        
                        break  # Follow first matching marker
            
            # Add info
            target_text = f"ID {target_id}" if target_id is not None else "ANY"
            markers_found = len(ids) if ids is not None else 0
            cv2.putText(image, f"Mode: ARUCO ({target_text}) | Found: {markers_found}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        elif mode == "face":
            # Face detection
            color_mask = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = face_detector.detectMultiScale(color_mask, 1.1, 3)
            
            if len(faces) > 0:
                # Follow largest face
                for (x, y, w, h) in faces:
                    found_area = w * h
                    if found_area > object_area:
                        object_area = found_area
                        object_x = x + w // 2
                        object_y = y + h // 2
                    
                    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 255), 2)
                
                if object_area > 0:
                    ball_location = [object_area, object_x, object_y]
                    cv2.circle(image, (int(object_x), int(object_y)), 5, (255, 0, 255), -1)
                    cv2.circle(image, (int(object_x), int(object_y)), 20, (255, 0, 255), 3)
            
            # Add info
            cv2.putText(image, f"Mode: FACE | Detected: {len(faces)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # Robot control logic
        if ball_location:
            object_area = ball_location[0]
            object_x = ball_location[1]
            
            # Calculate horizontal offset from center (-1.0 to 1.0)
            offset_from_center = (object_x - center_image_x) / (image_width / 2)
            
            # Calculate curve strength (0.0 to 1.0) based on distance from center
            # Objects near center get less curve, objects at edges get more curve
            curve_strength = abs(offset_from_center)
            curve_strength = min(1.0, max(0.0, curve_strength))  # Clamp to 0-1
            
            if (object_area > min_area) and (object_area < max_area):
                # Object is at good distance - follow it with smooth curves
                
                if offset_from_center > 0.1:  # Object is on the right
                    # Turn right - right motor slower, left motor faster
                    robot.right_forward(
                        speed=forward_speed,
                        left_curve=0.0,
                        right_curve=curve_strength
                    )
                elif offset_from_center < -0.1:  # Object is on the left
                    # Turn left - left motor slower, right motor faster
                    robot.left_forward(
                        speed=forward_speed,
                        left_curve=curve_strength,
                        right_curve=0.0
                    )
                else:  # Object is centered
                    # Go straight
                    robot.forward(forward_speed)
                    
            elif (object_area < min_area):
                # Object too far - turn to search
                # robot.left(turn_speed)
                robot.left_forward(turn_speed, left_curve=1)
            else:
                # Object too close - stop
                robot.stop()
        elif mode != 'manual':
            # No object found - search
            # robot.left(turn_speed)
            robot.left_forward(turn_speed, left_curve=1)
        
        # Draw center reference lines
        cv2.line(image, (int(center_image_x - image_width/3), 0), 
                 (int(center_image_x - image_width/3), image_height), (255, 0, 0), 2)
        cv2.line(image, (int(center_image_x + image_width/3), 0), 
                 (int(center_image_x + image_width/3), image_height), (255, 0, 0), 2)
        cv2.line(image, (int(center_image_x), 0), 
                 (int(center_image_x), image_height), (0, 255, 0), 3)
        
        # Add target info
        if ball_location:
            status_text = f"Target at ({int(object_x)}, {int(object_y)}). Area {object_area}"
            cv2.putText(image, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (0, 255, 0), 2)
        else:
            cv2.putText(image, "SEARCHING...", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, (0, 0, 255), 2)
        
        # Add distance info
        if current_distance is not None:
            color = (0, 255, 0) if current_distance > distance_threshold else (0, 0, 255)
            cv2.putText(initial_image, f"Distance: {current_distance }cm", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, color, 2)
        else:
            cv2.putText(initial_image, "Distance: N/A", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (128, 128, 128), 2)
        # Convert to JPEG
        _, buffer = cv2.imencode('.jpg', initial_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        initial_frame_jpeg = buffer.tobytes()
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_jpeg = buffer.tobytes()
        
        # Convert mask to JPEG (convert to BGR first)
        mask_jpeg = None
        if color_mask is not None:
            mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_GRAY2BGR)
            _, mask_buffer = cv2.imencode('.jpg', mask_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            mask_jpeg = mask_buffer.tobytes()
        
        # Update global frames
        current_frame = initial_frame_jpeg
        current_frame_with_contour = frame_jpeg
        current_mask = mask_jpeg
        
        time.sleep(sleep_time)  # 30 FPS



# ==================== HTTP HANDLERS ====================
async def index_handler(request):
    html = load_template("index.html", {"WIDTH": image_width, "HEIGHT": image_height})
    return web.Response(text=html, content_type="text/html")


async def target_follower_handler(request):
    html = load_template("target_follower.html", {"WIDTH_PLACEHOLDER": image_width + 30})
    return web.Response(text=html, content_type="text/html")

async def settings_handler(request):
    with settings_lock:
        html = load_template("settings.html", {
            "WIDTH": image_width,
            "HEIGHT": image_height,
            "MIN_AREA": minimum_area,
            "MAX_AREA": maximum_area,
            "HUE_MIN": hue_min,
            "HUE_MAX": hue_max,
            "SAT_MIN": sat_min,
            "SAT_MAX": sat_max,
            "VAL_MIN": val_min,
            "VAL_MAX": val_max,
            'LOWER': lower_color,
            'UPPER': upper_color,
            'SELECTED_640': 'selected' if image_width == 640 else '',
            'SELECTED_800': 'selected' if image_width == 800 else '',
            'SELECTED_1280': 'selected' if image_width == 1280 else '',
            'SELECTED_1920': 'selected' if image_width == 1920 else '',
            # Detection mode
            'CURRENT_MODE': detection_mode or 'manual',
            'SELECTED_MANUAL': 'selected' if detection_mode == 'manual' else '',
            'SELECTED_BALL': 'selected' if detection_mode == 'ball' else '',
            'SELECTED_ARUCO': 'selected' if detection_mode == 'aruco' else '',
            'SELECTED_FACE': 'selected' if detection_mode == 'face' else '',
            # Speed settings
            'FORWARD_SPEED': forward_speed,
            'TURN_SPEED': turn_speed,
            # Distance settings
            'DISTANCE_CHECKED': 'checked' if distance_enabled else '',
            'DISTANCE_THRESHOLD': distance_threshold
        })
    return web.Response(text=html, content_type="text/html")

async def mjpeg_stream_handler(request, stream_type):
    client_ip = request.remote

    with connection_lock:
        connection = f"{client_ip}-{stream_type}"
        active_connections.append(connection)
        logger.info("🎥 %s started | Active: %s", connection, len(active_connections))

    response = web.StreamResponse(
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close",
        },
    )
    await response.prepare(request)

    last_sent_frame = None
    try:
        while True:
            if stream_type == "main":
                frame = current_frame
            elif stream_type == 'contour':
                frame = current_frame_with_contour
            else:
                frame = current_mask
            # no frame yet or the same frame
            if frame is None or frame is last_sent_frame:
                await asyncio.sleep(0.01)
                continue
            last_sent_frame = frame
            await response.write(
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                frame +
                b"\r\n"
            )
            # per-client FPS limit
            await asyncio.sleep(sleep_time)
    except (asyncio.CancelledError, ClientConnectionResetError):
        pass
    finally:
        with connection_lock:
            conn_id = f"{client_ip}-{stream_type}"
            if conn_id in active_connections:
                active_connections.remove(conn_id)
            logger.info("❌ %s ended | Active: %s", conn_id, len(active_connections))

    return response

async def save_settings_handler(request):
    global image_width, image_height
    global minimum_area, maximum_area
    global hue_min, hue_max, sat_min, sat_max, val_min, val_max
    global lower_color, upper_color
    global detection_mode, forward_speed, turn_speed
    global distance_enabled, distance_threshold

    data = await request.post()

    with settings_lock:
        # Resolution settings
        new_width, new_height = map(int, data['resolution'].split('x'))
        resolution_changed = (new_width != image_width or new_height != image_height)
        image_width, image_height = new_width, new_height
        # Area settings
        minimum_area = int(data['min_area'])
        maximum_area = int(data['max_area'])

        # HSV settings
        hue_min = int(data['hue_min'])
        hue_max = int(data['hue_max'])
        sat_min = int(data['sat_min'])
        sat_max = int(data['sat_max'])
        val_min = int(data['val_min'])
        val_max = int(data['val_max'])
        lower_color = np.array([hue_min, sat_min, val_min])
        upper_color = np.array([hue_max, sat_max, val_max])

        # Detection mode
        new_detection_mode = data.get('detection_mode', 'manual')
        if detection_mode != new_detection_mode:
            detection_mode = new_detection_mode
            robot.stop()
        
        # Speed settings
        forward_speed = float(data.get('forward_speed', 0.7))
        turn_speed = float(data.get('turn_speed', 0.7))
        
        # Distance settings
        distance_enabled = 'distance_enabled' in data  # Checkbox
        distance_threshold = int(data.get('distance_threshold', 40))
        if resolution_changed:
            logger.info("📹 Reconfiguring camera to %sx%s...", new_width, new_height)
            configure_camera()

    raise web.HTTPSeeOther('/settings')


# ==================== WEBSOCKET HANDLER ====================
async def websocket_control_handler(request):
    """WebSocket endpoint for robot control"""
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    
    client_ip = request.remote
    logger.info(f"🎮 WebSocket connected: {client_ip}")
    
    # Send welcome message
    await ws.send_json({
        'status': 'ok',
        'message': 'Connected to robot controller'
    })
    
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                # Parse JSON command
                data = json.loads(msg.data)
                command = data.get('command', '')
                speed = data.get('speed', robot.speed)
                left_curve = data.get('left_curve', robot.speed)
                right_curve = data.get('right_curve', robot.speed)
                logger.debug(f"📨 Command from {client_ip}: {command}")
                
                # Execute command
                response = {'status': 'ok'}
                if hasattr(robot, command):
                    method = getattr(robot, command)
                    method(speed, left_curve, right_curve)
                    response['action'] = command
                    response['speed'] = speed
                    response['left_curve'] = left_curve
                    response['right_curve'] = right_curve
                else:
                    response = {
                        'status': 'error',
                        'message': f'Unknown command: {command}'
                    }
                # Send response
                await ws.send_json(response)
               
            elif msg.type == web.WSMsgType.ERROR:
                logger.error(f"WebSocket error: {ws.exception()}")
    except Exception as e:
        logger.error(f"❌ WebSocket error with {client_ip}: {e}")
    finally:
        logger.info(f"🎮 WebSocket disconnected: {client_ip}")
    return ws

# ==================== CONTROL PAGE HANDLER ====================
async def control_joystick_handler(request):
    """Serve robot control page"""
    html = load_template('control_joystick.html', {"WIDTH_PLACEHOLDER": image_width + 30})
    return web.Response(text=html, content_type='text/html')

async def mobile_handler(request):
    """Serve mobile control page"""
    html = load_template('mobile.html', {})
    return web.Response(text=html, content_type='text/html')

# ==================== CAMERA CAPTURE HANDLERS ====================
async def camera_handler(request):
    """Serve robot control page"""
    html = load_template('camera.html', {"WIDTH_PLACEHOLDER": image_width + 30})
    return web.Response(text=html, content_type='text/html')

async def capture_photo_handler(request):
    """Capture a single photo"""
    if detection_mode is None:
        return web.json_response({
            'status': 'error',
            'message': 'Camera not available or not initialized'
        }, status=500)
    
    try:
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'photo_{timestamp}.jpg'
        filepath = os.path.join(MEDIA_DIR, filename)
        
        with capture_lock:
            # Capture using existing camera instance
            # This uses the current camera configuration
            picam2.capture_file(filepath)
        
        logger.info(f"📸 Photo saved: {filename}")
        
        return web.json_response({
            'status': 'ok',
            'filename': filename,
            'path': filepath
        })
        
    except Exception as e:
        logger.error(f"❌ Photo capture error: {e}")
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)

async def start_video_handler(request):
    """Start video recording"""
    global recording, current_video_path, video_encoder, video_output
    
    if detection_mode is None:
        return web.json_response({
            'status': 'error',
            'message': 'Camera not available or not initialized'
        }, status=500)
    
    if recording:
        return web.json_response({
            'status': 'error',
            'message': 'Already recording'
        }, status=400)
    
    try:
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'video_{timestamp}.h264'
        filepath = os.path.join(MEDIA_DIR, filename)
        current_video_path = filepath
        
        with capture_lock:
            # Create encoder with high quality
            video_encoder = H264Encoder(bitrate=10000000)
            video_output = FileOutput(filepath)
            
            # Start encoder on existing camera
            picam2.start_encoder(video_encoder, video_output)
            recording = True
        
        logger.info(f"🎥 Video recording started: {filename}")
        
        return web.json_response({
            'status': 'ok',
            'filename': filename,
            'path': filepath
        })
        
    except Exception as e:
        logger.error(f"❌ Video start error: {e}")
        recording = False
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)

async def stop_video_handler(request):
    """Stop video recording"""
    global recording, current_video_path, video_encoder, video_output
    
    if detection_mode is None:
        return web.json_response({
            'status': 'error',
            'message': 'Camera not available'
        }, status=500)
    
    if not recording:
        return web.json_response({
            'status': 'error',
            'message': 'Not recording'
        }, status=400)
    
    try:
        with capture_lock:
            # Stop encoder
            if video_encoder:
                picam2.stop_encoder()
                video_encoder = None
                video_output = None
            
            recording = False
            filename = os.path.basename(current_video_path)
        
        logger.info(f"⏹️ Video recording stopped: {filename}")
        
        return web.json_response({
            'status': 'ok',
            'filename': filename,
            'path': current_video_path
        })
        
    except Exception as e:
        logger.error(f"❌ Video stop error: {e}")
        recording = False
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)

async def list_files_handler(request):
    """List all captured files"""
    try:
        files = sorted([
            f for f in os.listdir(MEDIA_DIR)
            if f.endswith(('.jpg', '.jpeg', '.h264', '.mp4', '.webm'))
        ], reverse=True)
        
        return web.json_response({
            'status': 'ok',
            'files': files
        })
        
    except Exception as e:
        logger.error(f"❌ List files error: {e}")
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)

async def download_file_handler(request):
    """Download a captured file"""
    filename = request.match_info['filename']
    filepath = os.path.join(MEDIA_DIR, filename)
    
    # Security check - ensure file is in captures folder
    if not os.path.abspath(filepath).startswith(os.path.abspath(MEDIA_DIR)):
        return web.json_response({
            'status': 'error',
            'message': 'Invalid file path'
        }, status=400)
    
    if not os.path.exists(filepath):
        return web.json_response({
            'status': 'error',
            'message': 'File not found'
        }, status=404)
    
    return web.FileResponse(
        filepath,
        headers={
            'Content-Disposition': f'attachment; filename="{filename}"'
        }
    )

async def delete_file_handler(request):
    """Delete a captured file"""
    filename = request.match_info['filename']
    filepath = os.path.join(MEDIA_DIR, filename)
    
    # Security check
    if not os.path.abspath(filepath).startswith(os.path.abspath(MEDIA_DIR)):
        return web.json_response({
            'status': 'error',
            'message': 'Invalid file path'
        }, status=400)
    
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            logger.info(f"🗑️ Deleted: {filename}")
            return web.json_response({
                'status': 'ok',
                'message': f'Deleted {filename}'
            })
        else:
            return web.json_response({
                'status': 'error',
                'message': 'File not found'
            }, status=404)
    except Exception as e:
        logger.error(f"❌ Delete error: {e}")
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)

async def save_audio_handler(request):
    """Save audio recording from client"""
    try:
        # Get audio data from POST request
        data = await request.post()
        audio_file = data.get('audio')
        
        if not audio_file:
            return web.json_response({
                'status': 'error',
                'message': 'No audio file provided'
            }, status=400)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'audio_{timestamp}.webm'
        filepath = os.path.join(MEDIA_DIR, filename)
        
        # Save audio file
        with open(filepath, 'wb') as f:
            f.write(audio_file.file.read())
        
        logger.info(f"🎤 Audio saved: {filename}")
        
         # Play the audio file
        # Try different audio players in order of preference
        players = [
            ['ffplay', '-nodisp', '-autoexit', filepath],  # ffmpeg
            # ['cvlc', '--play-and-exit', filepath],          # VLC
            # ['mpg123', filepath],                           # mpg123
            # ['aplay', filepath],                            # ALSA
        ]
        
        played = False
        for player_cmd in players:
            try:
                # Run player in background, don't wait for completion
                process = await asyncio.create_subprocess_exec(
                    *player_cmd,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL
                )
                logger.info(f"🔊 Playing audio with {player_cmd[0]}")
                played = True
                break
            except FileNotFoundError:
                continue
        
        if not played:
            logger.warning("⚠️  No audio player found. Install ffmpeg, vlc, or mpg123")
        return web.json_response({
            'status': 'ok',
            'filename': filename,
            'path': filepath
        })
        
    except Exception as e:
        logger.error(f"❌ Audio save error: {e}")
        return web.json_response({
            'status': 'error',
            'message': str(e)
        }, status=500)
# ==================== SETUP FUNCTION ====================

def setup_camera_routes(app):
    """
    Add camera capture routes to your aiohttp application
    Call this in your main() function
    """
    # Add routes
    app.router.add_get('/camera', camera_handler)
    app.router.add_post('/api/camera/photo', capture_photo_handler)
    app.router.add_post('/api/camera/video/start', start_video_handler)
    app.router.add_post('/api/camera/video/stop', stop_video_handler)
    app.router.add_get('/api/camera/files', list_files_handler)
    app.router.add_get('/api/camera/download/{filename}', download_file_handler)
    app.router.add_delete('/api/camera/delete/{filename}', delete_file_handler)
    app.router.add_post('/api/camera/audio', save_audio_handler)
    
    logger.info("📷 Camera capture routes added")
    logger.info(f"   Files save to: {MEDIA_DIR}")
    logger.info("   Access at: /camera")

def main():
    if detection_mode:
        threading.Thread(target=process_frames, daemon=True).start()
        # threading.Thread(target=process_faces_lores, daemon=True).start()
    if distance_enabled:
        threading.Thread(target=distance_sensing_thread, daemon=True).start()

    app = web.Application()
    app.router.add_get('/', index_handler)
    app.router.add_get('/target_follower', target_follower_handler)
    app.router.add_get('/settings', settings_handler)
    if detection_mode:
        app.router.add_get('/stream', lambda r: mjpeg_stream_handler(r, "main"))
        app.router.add_get('/contour', lambda r: mjpeg_stream_handler(r, "contour"))
        app.router.add_get('/mask', lambda r: mjpeg_stream_handler(r, "mask"))
    app.router.add_post('/save_settings', save_settings_handler)
    app.router.add_get('/control_joystick', control_joystick_handler)
    app.router.add_get('/mobile', mobile_handler)
    app.router.add_get('/ws/control', websocket_control_handler)
    setup_camera_routes(app)

    # Setup SSL context
    ssl_context = None
    cert_file = Path(__file__).parent / 'cert.pem'
    key_file = Path(__file__).parent / 'key.pem'
    
    if cert_file.exists() and key_file.exists():
        ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_context.load_cert_chain(str(cert_file), str(key_file))
        logger.info("🔒 HTTPS enabled")
    else:
        logger.warning("⚠️  No SSL certificates found. Running on HTTP only.")
        logger.warning(f"   Looking for: {cert_file} and {key_file}")

    web.run_app(app, host="0.0.0.0", port=5000, shutdown_timeout=2, ssl_context=ssl_context)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (GracefulExit, KeyboardInterrupt):
        logger.info("🛑 Shutdown signal received")
        pass
    finally:
        logger.info('👋 Server shutdown complete')
