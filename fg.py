import cv2
import numpy as np
import random

# -------------- Snowflake class -------------- #

class Snowflake:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.reset()

    def reset(self):
        # choose depth layer: far, mid, near
        self.layer = random.choice(["far", "mid", "near"])

        if self.layer == "far":
            self.size = random.randint(1, 2)
            self.vy = random.uniform(0.5, 1.5)
        elif self.layer == "mid":
            self.size = random.randint(2, 4)
            self.vy = random.uniform(1.5, 3.0)
        else:  # near
            self.size = random.randint(4, 7)
            self.vy = random.uniform(3.0, 5.0)

        self.x = random.randint(0, self.w - 1)
        self.y = random.randint(-self.h, 0)
        self.vx = random.uniform(-0.7, 0.7)
        self.state = "falling"   # or "stuck"

        # some flakes are "special" snowflake shapes
        self.shape = "circle"
        if random.random() < 0.25:  # 25% chance
            self.shape = "flake"

    def update(self, body_mask, flow):
        h, w = self.h, self.w

        # ---------------- FALLING STATE ---------------- #
        if self.state == "falling":
            self.x += self.vx
            self.y += self.vy

            # bounce on side borders a bit
            if self.x < 0:
                self.x = 0
                self.vx *= -1
            elif self.x >= w:
                self.x = w - 1
                self.vx *= -1

            # if passed bottom -> respawn
            if self.y >= h:
                self.reset()
                return

            ix, iy = int(self.x), int(self.y)
            if 0 <= ix < w and 0 <= iy < h:
                # collision with body
                if body_mask[iy, ix] > 0:
                    self.state = "stuck"
            return

        # ---------------- STUCK STATE ---------------- #
        if self.state == "stuck":
            ix, iy = int(self.x), int(self.y)

            if flow is not None and 0 <= ix < w and 0 <= iy < h:
                fx, fy = flow[iy, ix]

                # scale optical flow (it is in pixels/frame)
                self.x += fx * 0.8
                self.y += fy * 0.8

            # keep in bounds
            if self.x < 0:
                self.x = 0
            elif self.x >= w:
                self.x = w - 1

            if self.y < 0:
                self.y = 0
            elif self.y >= h:
                # if somehow fell off screen -> respawn
                self.reset()
                return

            ix, iy = int(self.x), int(self.y)

            # if no longer on body, let it fall again
            if not (0 <= ix < w and 0 <= iy < h and body_mask[iy, ix] > 0):
                self.state = "falling"
                # continue from same position with new fall params
                if self.layer == "far":
                    self.vy = random.uniform(0.5, 1.5)
                elif self.layer == "mid":
                    self.vy = random.uniform(1.5, 3.0)
                else:
                    self.vy = random.uniform(3.0, 5.0)
                self.vx = random.uniform(-0.7, 0.7)


# -------------- Icy color filter -------------- #

def apply_icy_filter(frame):
    # convert to float for safe scaling
    icy = frame.astype(np.float32)

    # boost blue, slightly reduce red to give cold look
    icy[..., 0] *= 1.25  # Blue channel
    icy[..., 2] *= 0.9   # Red channel

    # clamp
    icy = np.clip(icy, 0, 255).astype(np.uint8)

    # slight overall contrast/brightness tweak
    icy = cv2.addWeighted(icy, 1.1, np.zeros_like(icy), 0, -10)

    return icy


# -------------- Draw one snowflake -------------- #

def draw_snowflake(img, flake):
    x = int(flake.x)
    y = int(flake.y)
    s = flake.size

    # simple bounds check
    if x < 0 or y < 0 or x >= img.shape[1] or y >= img.shape[0]:
        return

    if flake.shape == "circle":
        cv2.circle(img, (x, y), s, (255, 255, 255), -1)
    else:
        # small snowflake: a circle + cross lines
        cv2.circle(img, (x, y), max(1, s - 1), (255, 255, 255), 1)
        cv2.line(img, (x - s, y), (x + s, y), (255, 255, 255), 1)
        cv2.line(img, (x, y - s), (x, y + s), (255, 255, 255), 1)
        # diagonal arms (optional)
        if s > 2:
            cv2.line(img, (x - s, y - s), (x + s, y + s), (255, 255, 255), 1)
            cv2.line(img, (x - s, y + s), (x + s, y - s), (255, 255, 255), 1)


# -------------- Main loop -------------- #

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=50,
        detectShadows=False
    )

    # Get first frame to init dimensions and prev_gray
    ret, frame = cap.read()
    if not ret:
        print("Cannot read from camera")
        return

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Create snowflakes
    NUM_FLAKES = 700  # a bit more now
    flakes = [Snowflake(w, h) for _ in range(NUM_FLAKES)]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        # apply icy color filter first
        frame_icy = apply_icy_filter(frame)

        gray = cv2.cvtColor(frame_icy, cv2.COLOR_BGR2GRAY)

        # ---- Body mask via background subtraction ---- #
        fg_mask = back_sub.apply(frame_icy)

        # Clean mask
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel, iterations=1)
        body_mask = fg_mask

        # ---- Optical flow between previous and current frame ---- #
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            0.5,   # pyr_scale
            3,     # levels
            15,    # winsize
            3,     # iterations
            5,     # poly_n
            1.2,   # poly_sigma
            0      # flags
        )

        # ---- Update flakes ---- #
        for flake in flakes:
            flake.update(body_mask, flow)

        # ---- Draw snow on overlay ---- #
        overlay = frame_icy.copy()

        for flake in flakes:
            draw_snowflake(overlay, flake)

        # blend snow overlay with icy frame
        snow_frame = cv2.addWeighted(overlay, 0.9, frame_icy, 0.1, 0)

        # IMPORTANT: we removed the black/white mask preview here

        cv2.imshow("Snowfall + Icy Filter (ESC to quit)", snow_frame)

        # prepare for next loop
        prev_gray = gray.copy()

        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
