
import cv2
import numpy as np
import time
import threading

STYLES = {
    name: np.random.default_rng(seed).normal(
        0, 1, (1, 1, 1, 100)
    ).astype(np.float32)
    for name, seed in [
        ("Comic", 1),
        ("Dream", 2),
        ("Neon", 3)
    ]
}

style_names = list(STYLES.keys())
current_style = 0
running = True

shared = {
    "photo": None,
    "poster": None
}

def poster_ai(content_image, style_numbers):
    if content_image.ndim != 4:
        raise ValueError("Invalid image dimensions")

    if content_image.max() > 1:
        raise ValueError("Image must be between 0 and 1")

    colour = 1 / (
        1 + np.exp(-style_numbers.reshape(100)[:3])
    )

    return np.clip(
        content_image * 0.4 + colour * 0.6,
        0, 1
    )

def create_poster(photo, style):
    image = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    x = image.astype(np.float32)[None] / 255

    y = poster_ai(x, STYLES[style])[0]
    result = (np.clip(y, 0, 1) * 255).astype(np.uint8)
    result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    if style == "Comic":
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 5),
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            9,
            5
        )
        result = cv2.bitwise_and(result, result, mask=edges)

    elif style == "Dream":
        result = cv2.bilateralFilter(result, 9, 100, 100)
        result = cv2.convertScaleAbs(result, alpha=1.2, beta=20)

    elif style == "Neon":
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1].astype(np.int16) * 2,
            0, 255
        ).astype(np.uint8)

        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        edges = cv2.Canny(photo, 80, 150)
        glow = cv2.applyColorMap(edges, cv2.COLORMAP_HOT)
        result = cv2.addWeighted(result, 0.75, glow, 0.5, 0)

    return result

def painting_worker():
    last_photo = None

    while running:
        photo = shared["photo"]

        if photo is None or photo is last_photo:
            time.sleep(0.005)
            continue

        last_photo = photo.copy()
        style = style_names[current_style]

        try:
            shared["poster"] = create_poster(last_photo, style)
        except Exception as error:
            print("Painting error:", error)

worker = threading.Thread(target=painting_worker, daemon=True)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Webcam not found. Check your camera connection.")

worker.start()

print("POSTER STUDIO STARTED")
print("1 = Comic | 2 = Dream | 3 = Neon")
print("S = Save poster | Q = Quit")

frames = 0
start_time = time.time()
fps = 0

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Camera frame unavailable")
            break

        photo = cv2.flip(frame, 1)
        shared["photo"] = photo.copy()

        poster = shared["poster"]

        if poster is None:
            poster = photo.copy()

        left = cv2.resize(photo, (640, 480))
        right = cv2.resize(poster, (640, 480))
        screen = np.hstack((left, right))

        frames += 1
        elapsed = time.time() - start_time

        if elapsed >= 1:
            fps = frames / elapsed
            frames = 0
            start_time = time.time()

        cv2.putText(
            screen, "LIVE CAMERA", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 0), 2
        )

        cv2.putText(
            screen, "POSTER: " + style_names[current_style],
            (660, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 255), 2
        )

        cv2.putText(
            screen, f"FPS: {fps:.1f}", (20, 460),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 255), 2
        )

        cv2.putText(
            screen, "1 Comic | 2 Dream | 3 Neon | S Save | Q Quit",
            (660, 460), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 2
        )

        cv2.imshow("POSTER STUDIO - LIVE WEBCAM", screen)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            current_style = 0

        elif key == ord("2"):
            current_style = 1

        elif key == ord("3"):
            current_style = 2

        elif key == ord("s"):
            filename = time.strftime("poster_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(filename, poster)
            print("Poster saved:", filename)

        elif key in (ord("q"), 27):
            break

finally:
    running = False
    worker.join(timeout=2)
    camera.release()
    cv2.destroyAllWindows()
    print("POSTER STUDIO CLOSED")
