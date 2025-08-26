from flask import Flask, render_template, Response, request, jsonify, url_for
import cv2
from paddleocr import PaddleOCR
from gtts import gTTS
import os
import time

app = Flask(__name__)

# Initialize OCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# OpenCV Camera
camera = cv2.VideoCapture(0)

# File paths
IMAGE_PATH = os.path.join(app.static_folder, "captured.jpg")
AUDIO_PATH = os.path.join(app.static_folder, "output.mp3")

# ---------- ROUTES ----------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/status')
def status():
    return jsonify({"status": "ok"})

# Stream live video
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Capture image, perform OCR, and generate TTS
@app.route('/capture', methods=['POST'])
def capture():
    success, frame = camera.read()
    if not success:
        return jsonify({"status": "Capture Failed"}), 500

    if not os.path.exists(app.static_folder):
        os.makedirs(app.static_folder)

    # Save captured image
    cv2.imwrite(IMAGE_PATH, frame)

    # OCR
    print("🔍 Performing OCR...")
    results = ocr.ocr(IMAGE_PATH)
    text = "\n".join([line[1][0] for line in results[0]]) if results else ""
    if not text.strip():
        text = "No text detected."

    # TTS
    print("🔊 Converting text to speech...")
    tts = gTTS(text)
    tts.save(AUDIO_PATH)

    return jsonify({
        "status": "Image Captured and Processed",
        "image": url_for('static', filename='captured.jpg') + f"?v={int(time.time())}",
        "text": text,
        "audio": url_for('static', filename='output.mp3') + f"?v={int(time.time())}"
    })

if __name__ == '__main__':
    app.run(debug=True)
