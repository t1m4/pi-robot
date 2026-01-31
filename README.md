# 🤖 Raspberry Pi Robot Controller

A comprehensive web-based robot control system for Raspberry Pi with real-time video streaming, object detection, and autonomous target following capabilities.

## ✨ Features

### 🎯 Object Detection & Tracking
- **Ball Detection**: Color-based HSV tracking with customizable thresholds
- **ArUco Marker Detection**: Follow specific ArUco markers or any detected marker
- **Face Detection**: Real-time face tracking using Haar Cascade classifier
- **Manual Control**: Direct joystick/button control via web interface

### 🎥 Camera System
- Real-time MJPEG streaming at up to 1920x1080 resolution
- Multi-stream support (raw, contour overlay, color mask)
- Photo capture with timestamp
- Video recording (H.264 format)
- Audio recording with playback
- Media gallery with download/delete capabilities

### 🕹️ Control Interfaces
- **Desktop Control**: Full-featured joystick interface using arrows
- **Mobile Control**: Touch-optimized mobile interface
- **WebSocket**: Real-time bidirectional communication
- **Autonomous Mode**: Automatic target following with smooth curve-based movement

### 📏 Safety Features
- Ultrasonic distance sensor integration
- Configurable collision avoidance (default: 40cm threshold)
- Automatic stop when obstacles detected
- Real-time distance monitoring overlay

### ⚙️ Customizable Settings
- Multiple resolution options (640x480, 800x600, 1280x720, 1920x1080)
- Adjustable HSV color ranges for ball detection
- Detection area thresholds
- Forward and turn speed controls
- Distance sensor enable/disable
- Detection mode switching

## 🔧 Hardware Requirements

Most os hardware was copied from [the-raspberry-pi-guy](https://github.com/the-raspberry-pi-guy/raspirobots) book and some of software was vibe coded


## 🎮 Usage

### (Optional) Generate SSL Certificates for HTTPS
```bash
openssl req -x509 -newkey rsa:4096 -nodes -out cert.pem -keyout key.pem -days 365
```

### Starting the Server
```bash
python3 main.py
```

The server will start on:
- **HTTP**: `http://<pi-ip-address>:5000`
- **HTTPS**: `https://<pi-ip-address>:5000` (if certificates present)


### Web Interfaces

#### 🏠 Home Page (`/`)
Main landing page with links to all features and system info.

#### 🎯 Target Follower (`/target_follower`)
Autonomous tracking interface showing:
- Live camera feed with detection overlay
- Contour visualization
- Color mask view
- Real-time status updates

#### 🕹️ Manual Control (`/control_joystick`)
Desktop control interface with:
- Interactive joystick (click-based)
- Direction buttons
- Speed slider
- Stop button
- Live camera preview

#### 📱 Mobile Control (`/mobile`)
Touch-optimized interface for smartphones with:
- Touch-friendly buttons
- Simplified layout
- Speed control
- Live video feed

#### 📷 Camera (`/camera`)
Media capture interface with:
- Photo capture
- Video recording (start/stop)
- Audio recording
- Media gallery
- Download/delete files

#### ⚙️ Settings (`/settings`)
Configuration panel for:
- Detection mode selection
- Resolution adjustment
- HSV color tuning
- Speed settings
- Distance sensor configuration
- Real-time preview

## 🎨 Detection Modes

### 🟢 Ball Detection Mode
Tracks objects based on HSV color values:
1. Go to Settings
2. Select "Ball Detection"
3. Adjust HSV sliders while viewing the mask
4. Set minimum/maximum area thresholds
5. Save settings

**Default values**: Green ball detection (Hue: 40-80, Sat: 100-255, Val: 30-255)

### 🔲 ArUco Marker Mode
Follows ArUco markers (4x4_50 dictionary):
1. Print ArUco markers (IDs 0-49)
2. Select "ArUco Detection" in settings
3. Optionally specify target marker ID
4. Robot will track the specified marker (or any marker if ID not set)

### 👤 Face Detection Mode
Tracks human faces using Haar Cascade:
1. Select "Face Detection" in settings
2. Robot will automatically follow detected faces
3. Follows the largest face when multiple detected

### 🎮 Manual Mode
Complete manual control:
1. Select "Manual" in settings
2. Use joystick or mobile interface
3. No autonomous movement

