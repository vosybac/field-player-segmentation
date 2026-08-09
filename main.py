"""
Field & Player Segmentation - Computer Vision.

Phan tich anh san bong:
  1. Hoc mau sac san bong (chon mau xanh co)
  2. Tach san bong ra 1 hinh
  3. Tach cau thu trong san ra 1 hinh

Su dung:
    python main.py --image path/to/image.jpg
    python main.py --image path/to/image.jpg --field-only
    python main.py --image path/to/image.jpg --players-only
    python main.py --video path/to/video.avi
    python main.py --video path/to/video.avi --frame-step 3 --max-frames 300

Web App (upload anh + xem ket qua):
    python app.py
    Mo browser: http://127.0.0.1:5000
"""

import cv2
import numpy as np
import argparse
import os


class FieldPlayerSegmenter:
    def __init__(self):
        self.lower_green = np.array([35, 40, 40])
        self.upper_green = np.array([85, 255, 255])
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.team_centers = None
        self.brighter_team = 0
        self.darker_team = 1
        self.team_draw_colors = None
        self.team_names = {0: "A", 1: "B"}

    def learn_field_color(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        mask = (
            (h_channel > 30) & (h_channel < 90) &
            (s_channel > 30) & (v_channel > 30)
        ).astype(np.uint8) * 255

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_large)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)

        green_pixels = hsv[mask > 0]
        if len(green_pixels) == 0:
            print("[WARN] Khong tim thay pixel xanh, dung threshold mac dinh.")
            return

        h_mean, h_std = int(green_pixels[:, 0].mean()), int(green_pixels[:, 0].std())
        s_mean, s_std = int(green_pixels[:, 1].mean()), int(green_pixels[:, 1].std())
        v_mean, v_std = int(green_pixels[:, 2].mean()), int(green_pixels[:, 2].std())

        h_low = max(0, h_mean - h_std * 2)
        h_high = min(180, h_mean + h_std * 2)
        s_low = max(0, s_mean - s_std * 2)
        s_high = min(255, s_mean + s_std * 2)
        v_low = max(0, v_mean - v_std)
        v_high = min(255, v_mean + v_std * 2)

        self.lower_green = np.array([h_low, s_low, v_low])
        self.upper_green = np.array([h_high, s_high, v_high])

        print(f"[Field] Hoc mau san bong: H=[{h_low}..{h_high}] S=[{s_low}..{s_high}] V=[{v_low}..{v_high}]")

    def get_field_mask(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_large)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel_large, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            field_mask = np.zeros_like(mask)
            cv2.drawContours(field_mask, [largest], -1, 255, -1)
            field_mask = cv2.morphologyEx(field_mask, cv2.MORPH_CLOSE, self.kernel_large)
            return field_mask
        return mask

    def extract_field(self, image):
        mask = self.get_field_mask(image)
        field = cv2.bitwise_and(image, image, mask=mask)

        fg_mask = (mask > 0).astype(np.uint8)
        y_indices, x_indices = np.where(fg_mask)
        if len(y_indices) == 0:
            return field, mask

        x1, x2 = x_indices.min(), x_indices.max()
        y1, y2 = y_indices.min(), y_indices.max()
        cropped = field[y1:y2, x1:x2]

        return cropped, mask

    def detect_players(self, image, field_mask):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        green_mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, self.kernel)

        non_green_on_field = cv2.bitwise_and(
            cv2.bitwise_not(green_mask), field_mask
        )

        non_green_on_field = cv2.morphologyEx(non_green_on_field, cv2.MORPH_CLOSE, self.kernel)
        non_green_on_field = cv2.morphologyEx(non_green_on_field, cv2.MORPH_OPEN, self.kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            non_green_on_field, connectivity=8
        )

        players = []
        player_crops = []
        h_img, w_img = image.shape[:2]
        field_area = cv2.countNonZero(field_mask)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]

            aspect = h / max(w, 1)
            bbox_area = w * h
            fill_ratio = area / max(bbox_area, 1)
            field_ratio = field_area / max(h_img * w_img, 1)

            min_player = max(80, h_img * w_img * field_ratio * 0.0005)
            max_player = h_img * w_img * field_ratio * 0.15

            if area < min_player or area > max_player:
                continue
            if aspect < 0.4 or aspect > 6.0:
                continue
            if fill_ratio < 0.15:
                continue
            if w > w_img * 0.15 or h > h_img * 0.4:
                continue

            players.append({"bbox": (x, y, x + w, y + h), "area": area, "aspect": aspect})
            player_crop = image[y:y+h, x:x+w]
            player_crops.append(player_crop)

        return players, player_crops

    def process(self, image_path, output_dir="output"):
        os.makedirs(output_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]

        image = cv2.imread(image_path)
        if image is None:
            print(f"Loi: Khong doc duoc anh '{image_path}'")
            return False

        print(f"\nDang xu ly: {image_path} ({image.shape[1]}x{image.shape[0]})")
        h, w = image.shape[:2]

        cv2.imwrite(os.path.join(output_dir, f"{base}_original.png"), image)
        print(f"[1] Da luu anh goc: {base}_original.png")

        print("Dang hoc mau san bong...")
        self.learn_field_color(image)

        print("Dang tach san bong...")
        field_crop, field_mask = self.extract_field(image)

        field_overlay = image.copy()
        field_overlay[field_mask > 0] = field_overlay[field_mask > 0] * 0.6 + np.array([0, 200, 0], dtype=np.uint8) * 0.4

        cv2.imwrite(os.path.join(output_dir, f"{base}_field_mask.png"), field_mask)
        cv2.imwrite(os.path.join(output_dir, f"{base}_field.png"), field_crop)
        cv2.imwrite(os.path.join(output_dir, f"{base}_field_overlay.png"), field_overlay)
        print(f"[2] Da luu san bong: {base}_field.png")

        print("Dang phat hien cau thu...")
        players, player_crops = self.detect_players(image, field_mask)

        if not players:
            print("[WARN] Khong tim thay cau thu nao!")
            cv2.imwrite(os.path.join(output_dir, f"{base}_players.png"), image.copy())
        else:
            result = image.copy()
            for p in players:
                x1, y1, x2, y2 = p["bbox"]
                cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(result, f"Player", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            cv2.imwrite(os.path.join(output_dir, f"{base}_players.png"), result)
            print(f"[3] Tim thay {len(players)} cau thu, da luu: {base}_players.png")

            player_dir = os.path.join(output_dir, f"{base}_players_crops")
            os.makedirs(player_dir, exist_ok=True)
            for i, crop in enumerate(player_crops):
                cv2.imwrite(os.path.join(player_dir, f"player_{i+1}.png"), crop)

            if player_crops:
                rows = 1
                cols = min(len(player_crops), 8)
                cell_h, cell_w = 120, 80
                grid = np.ones((cell_h * rows, cell_w * cols, 3), dtype=np.uint8) * 255
                for i, crop in enumerate(player_crops[:cols]):
                    ch, cw = crop.shape[:2]
                    scale = min(cell_w / max(cw, 1), cell_h / max(ch, 1))
                    if scale < 1:
                        new_w, new_h = int(cw * scale), int(ch * scale)
                        crop = cv2.resize(crop, (new_w, new_h))
                    ch2, cw2 = crop.shape[:2]
                    x_off = (cell_w - cw2) // 2
                    y_off = (cell_h - ch2) // 2
                    grid[y_off:y_off+ch2, i*cell_w+x_off:i*cell_w+x_off+cw2] = crop

                cv2.imwrite(os.path.join(output_dir, f"{base}_players_grid.png"), grid)

        print(f"\nHoan thanh! Tat ca ket qua duoc luu trong '{output_dir}/'")
        return True

    def _draw_players(self, image, players, teams=None, track_ids=None):
        result = image.copy()
        for i, p in enumerate(players):
            x1, y1, x2, y2 = p["bbox"]
            team = 2
            if teams is not None and 0 <= teams[i] <= 1:
                team = teams[i]
            if team in (0, 1) and self.team_draw_colors is not None:
                color = self.team_draw_colors[team]
            else:
                color = (0, 255, 255)
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 1)
            if track_ids is not None:
                cv2.putText(result, f"#{track_ids[i]}", (x1, max(y1 - 3, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.2, color, 1)
        return result

    def _jersey_signature(self, crop):
        h_c, w_c = crop.shape[:2]
        if h_c < 12 or w_c < 4:
            return None
        y0, y1 = int(h_c * 0.2), int(h_c * 0.65)
        torso = crop[max(y0, 0):max(y1, y0 + 1), :]
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        grass = (h_ch > 20) & (h_ch < 100) & (s_ch > 30) & (v_ch > 25)
        dilate_iter = 1 if h_c < 40 else 2
        grass_d = cv2.dilate(grass.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                             iterations=dilate_iter).astype(bool)
        not_grass = ~grass_d

        white = (s_ch < 50) & (v_ch > 130) & not_grass
        dark = (v_ch < 85) & not_grass
        colored = (s_ch > 60) & (v_ch > 70) & not_grass

        n_col = int(colored.sum())
        n_white = int(white.sum())
        n_dark = int(dark.sum())

        if n_col >= 8 and n_col >= n_white:
            h_vals = h_ch[colored]
            h_mode = int(np.bincount(h_vals.ravel(), minlength=180).argmax())
            return (h_mode, int(s_ch[colored].mean()), int(v_ch[colored].mean()))

        if n_white > max(10, n_col):
            return (0, 0, 255)
        if n_dark > max(10, n_col):
            return (0, 0, 40)
        return None

    @staticmethod
    def _team_dist(a, b):
        dh = min(abs(a[0] - b[0]), 180 - abs(a[0] - b[0]))
        return dh + abs(a[1] - b[1]) * 0.1 + abs(a[2] - b[2]) * 0.1

    def classify_team(self, sig):
        if self.team_centers is None or sig is None:
            return -1
        best, best_d = -1, float("inf")
        for i, c in enumerate(self.team_centers):
            d = self._team_dist(sig, c)
            if d < best_d:
                best, best_d = i, d
        return best if best_d <= 50 else -1

    def learn_team_colors(self, samples):
        def grass_like(sig):
            return 20 <= sig[0] <= 100 and sig[1] > 50 and 40 <= sig[2] <= 200

        valid = [s for s in samples if s is not None and not grass_like(s)]
        self.team_centers = None
        if len(valid) < 20:
            print("[WARN] Khong du du lieu mau de phan nhoi 2 doi.")
            return False
        arr = np.array(valid, dtype=np.float32)
        h_rad = np.deg2rad(arr[:, 0] * 2)
        features = np.column_stack([np.sin(h_rad), np.cos(h_rad),
                                    arr[:, 1] / 255.0, arr[:, 2] / 255.0])
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, _, centers = cv2.kmeans(features, 2, None, criteria, 10,
                                   cv2.KMEANS_PP_CENTERS)
        self.team_centers = []
        for c in np.atleast_2d(centers):
            angle = np.rad2deg(np.arctan2(c[0], c[1]))
            if angle < 0:
                angle += 360.0
            hue = int(angle / 2.0)
            self.team_centers.append((hue, int(c[2] * 255), int(c[3] * 255)))

        if self.team_centers[0][2] >= self.team_centers[1][2]:
            self.brighter_team, self.darker_team = 0, 1
        else:
            self.brighter_team, self.darker_team = 1, 0
        self.team_draw_colors = {
            self.brighter_team: (0, 255, 255),
            self.darker_team: (255, 0, 0),
        }
        self.team_names = {self.brighter_team: "Yellow",
                           self.darker_team: "Blue"}
        print(f"[Teams] Team sang (V={self.team_centers[self.brighter_team][2]}): "
              f"H={self.team_centers[self.brighter_team][0]} "
              f"S={self.team_centers[self.brighter_team][1]} -> YELLOW")
        print(f"[Teams] Team toi (V={self.team_centers[self.darker_team][2]}): "
              f"H={self.team_centers[self.darker_team][0]} "
              f"S={self.team_centers[self.darker_team][1]} -> BLUE")
        return True

    def _collect_team_samples(self, video_path, max_frames=250):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // max_frames)
        samples = []
        idx = 0
        while idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break
            field_mask = self.get_field_mask(frame)
            _, crops = self.detect_players(frame, field_mask)
            for c in crops:
                sig = self._jersey_signature(c)
                if sig is not None:
                    samples.append(sig)
            if len(samples) >= max_frames * 4:
                break
            idx += step
        cap.release()
        return samples

    def process_video(self, video_path, output_dir="output", frame_step=1,
                      max_frames=None, show=True, save_video=True,
                      save_frames=False, players_log=True, show_field=True,
                      classify_teams=True, team_sample_frames=250,
                      tracking=True, long_view_filter=True,
                      long_view_ratio=0.5):
        os.makedirs(output_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(video_path))[0]

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Loi: Khong mo duoc video '{video_path}'")
            return False

        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if fps_in <= 0 or fps_in != fps_in:
            fps_in = 25.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\nDang xu ly video: {video_path} "
              f"({frame_w}x{frame_h}, {fps_in:.1f} fps, {total_frames} frames)")

        print("Dang hoc mau san bong tu frame dau...")
        ret, first_frame = cap.read()
        if not ret:
            print("Loi: Khong doc duoc frame dau tien.")
            cap.release()
            return False
        self.learn_field_color(first_frame)

        self.team_centers = None
        if classify_teams:
            print("Dang hoc mau cua 2 doi tu cac frame mau...")
            samples = self._collect_team_samples(video_path, team_sample_frames)
            self.learn_team_colors(samples)

        writer = None
        out_path = None
        if save_video:
            suffix = "_teams" if classify_teams else ""
            out_path = os.path.join(output_dir, f"{base}_segmented{suffix}.mp4")
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps_in, (frame_w, frame_h))
            if not writer.isOpened():
                print("[WARN] Khong tao duoc video ket qua, bo qua buoc luu video.")
                writer = None
                out_path = None

        frames_dir = None
        if save_frames:
            frames_dir = os.path.join(output_dir, f"{base}_frames")
            os.makedirs(frames_dir, exist_ok=True)

        log_file = None
        log_path = None
        if players_log:
            log_path = os.path.join(output_dir, f"{base}_players_log.txt")
            log_file = open(log_path, "w", encoding="utf-8")
            log_file.write("# frame, num_players, yellow, blue, other\n")

        window_name = "Field & Player Segmentation - Video"
        if show:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 960, 540)

        start_time = cv2.getTickCount()
        frame_idx = 0
        processed = 0
        n_skipped = 0
        total_players = 0
        total_yellow = 0
        total_blue = 0
        total_others = 0
        last_players = []
        last_teams = None
        last_ids = None
        n_matched = 0
        field_mask = None
        tracker = PlayerTracker() if tracking else None

        while True:
            if frame_idx == 0:
                frame = first_frame
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            is_long_view = False
            if frame_idx % frame_step == 0:
                field_mask = self.get_field_mask(frame)
                field_area = cv2.countNonZero(field_mask)
                field_ratio = field_area / max(frame_w * frame_h, 1)
                is_long_view = (not long_view_filter) or field_ratio >= long_view_ratio

                if not is_long_view:
                    if tracker is not None:
                        tracker.tracks = []
                    last_players = []
                    last_teams = None
                    last_ids = None
                    n_matched = 0
                    n_skipped += 1
                else:
                    last_players, last_crops = self.detect_players(frame, field_mask)
                    det_bboxes = [p["bbox"] for p in last_players]
                    if self.team_centers is not None:
                        det_teams = [self.classify_team(self._jersey_signature(c))
                                     for c in last_crops]
                    else:
                        det_teams = [-1] * len(det_bboxes)

                    if tracker is not None:
                        tracked = tracker.update(det_bboxes, det_teams,
                                                 (frame_w, frame_h))
                        last_players = [{"bbox": t["bbox"]} for t in tracked]
                        last_teams = [t["team"] for t in tracked]
                        last_ids = [t["id"] for t in tracked]
                        n_matched = sum(1 for t in tracked if t["matched"])
                    else:
                        last_teams = det_teams
                        last_ids = None
                        n_matched = len(det_bboxes)

                    if self.team_centers is not None:
                        if tracker is not None:
                            count_teams = [t["team"] for t in tracked if t["matched"]]
                        else:
                            count_teams = det_teams
                        n_yellow = count_teams.count(self.brighter_team)
                        n_blue = count_teams.count(self.darker_team)
                        n_other = count_teams.count(-1)
                        total_yellow += n_yellow
                        total_blue += n_blue
                        total_others += n_other
                    processed += 1
                    total_players += n_matched
                    if log_file is not None:
                        if self.team_centers is not None:
                            log_file.write(f"{frame_idx}, {n_matched}, "
                                           f"{n_yellow}, {n_blue}, {n_other}\n")
                        else:
                            log_file.write(f"{frame_idx}, {n_matched}, -1, -1, -1\n")

            result = self._draw_players(frame, last_players, last_teams, last_ids)
            if show_field and is_long_view and field_mask is not None:
                contours, _ = cv2.findContours(field_mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

            if writer is not None:
                writer.write(result)

            if save_frames and frame_idx % frame_step == 0:
                cv2.imwrite(os.path.join(frames_dir, f"frame_{frame_idx:06d}.png"),
                            result)

            if show:
                info = f"Frame {frame_idx}/{max(total_frames - 1, 0)} | Players: {n_matched}"
                if tracker is not None:
                    info += f" (tracks: {len(last_players)})"
                if self.team_centers is not None and last_teams is not None:
                    info += f" | Yellow:{n_yellow} Blue:{n_blue} ?:{n_other}"
                cv2.putText(result, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                cv2.imshow(window_name, result)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[INFO] Nhan 'q', dung xu ly video.")
                    break

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break

        elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        cap.release()
        if writer is not None:
            writer.release()
        if log_file is not None:
            log_file.close()
        if show:
            cv2.destroyAllWindows()

        avg = total_players / max(processed, 1)
        print(f"\nHoan thanh! Xu ly {processed} long-view frames "
              f"(bo qua {n_skipped} frames khong phai long-view), "
              f"tong {total_players} cau thu (trung binh {avg:.1f}/frame)")
        if self.team_centers is not None:
            print(f"[Teams] Phan bo: Yellow={total_yellow}, "
                  f"Blue={total_blue}, khac={total_others}")
        print(f"Thoi gian xu ly: {elapsed:.1f}s "
              f"({processed / max(elapsed, 1e-6):.1f} frame/s)")
        if out_path:
            print(f"Video ket qua: {out_path}")
        if frames_dir:
            print(f"Frames da luu: {frames_dir}/")
        if log_path:
            print(f"Log cau thu/frame: {log_path}")
        return True


class PlayerTrack:
    def __init__(self, track_id, bbox, team):
        self.id = track_id
        self.bbox = np.array(bbox, dtype=np.float32)
        self.velocity = np.zeros(4, dtype=np.float32)
        self.age = 1
        self.misses = 0
        self.matched = True
        self.had_valid_team = team in (0, 1)
        self.team_scores = [1.0, 0.0] if team == 0 else (
            [0.0, 1.0] if team == 1 else [0.0, 0.0])

    def predict(self):
        return self.bbox + self.velocity

    @property
    def team(self):
        if not self.had_valid_team:
            return -1
        return 0 if self.team_scores[0] >= self.team_scores[1] else 1


class PlayerTracker:
    def __init__(self, max_misses=15, team_decay=0.9, smooth=0.45,
                 iou_thresh=0.15, dist_thresh=120.0):
        self.tracks = []
        self.next_id = 1
        self.max_misses = max_misses
        self.team_decay = team_decay
        self.smooth = smooth
        self.iou_thresh = iou_thresh
        self.dist_thresh = dist_thresh

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / max(ua, 1e-6)

    def update(self, det_bboxes, det_teams, frame_size=None):
        dets = list(zip(det_bboxes, det_teams))
        for trk in self.tracks:
            trk.matched = False
            trk.team_scores = [s * self.team_decay for s in trk.team_scores]
            trk.misses += 1

        candidates = []
        for ti, trk in enumerate(self.tracks):
            pred = trk.predict()
            for di, (bbox, _) in enumerate(dets):
                iou = self._iou(pred, bbox)
                cxo = (bbox[0] + bbox[2]) / 2 - (pred[0] + pred[2]) / 2
                cyo = (bbox[1] + bbox[3]) / 2 - (pred[1] + pred[3]) / 2
                if iou >= self.iou_thresh and cxo * cxo + cyo * cyo <= self.dist_thresh ** 2:
                    candidates.append((iou, ti, di))
        candidates.sort(key=lambda c: -c[0])

        used_trk, used_det = set(), set()
        for _, ti, di in candidates:
            if ti in used_trk or di in used_det:
                continue
            used_trk.add(ti)
            used_det.add(di)
            trk = self.tracks[ti]
            det_bbox, det_team = dets[di]
            det = np.array(det_bbox, dtype=np.float32)
            pred = trk.predict()
            new_bbox = self.smooth * det + (1 - self.smooth) * pred
            trk.velocity = new_bbox - trk.bbox
            trk.bbox = new_bbox
            if frame_size is not None:
                trk.bbox[[0, 2]] = np.clip(trk.bbox[[0, 2]], 0, frame_size[0])
                trk.bbox[[1, 3]] = np.clip(trk.bbox[[1, 3]], 0, frame_size[1])
            trk.age += 1
            trk.misses = 0
            trk.matched = True
            if det_team in (0, 1):
                trk.team_scores[det_team] += 1.0
                trk.had_valid_team = True

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        for di, (bbox, team) in enumerate(dets):
            if di not in used_det:
                self.tracks.append(PlayerTrack(self.next_id, bbox, team))
                self.next_id += 1

        result = []
        for trk in self.tracks:
            bx1, by1, bx2, by2 = [int(round(v)) for v in trk.bbox]
            result.append({
                "id": trk.id,
                "bbox": (bx1, by1, bx2, by2),
                "team": trk.team,
                "matched": trk.matched,
            })
        return result


def interactive_mode(image_path, output_dir="output"):
    segmenter = FieldPlayerSegmenter()
    image = cv2.imread(image_path)
    if image is None:
        print(f"Loi: Khong doc duoc anh '{image_path}'")
        return

    window_name = "Field & Player Segmentation"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 800)

    def update(val=0):
        h_low = cv2.getTrackbarPos("H Low", window_name)
        h_high = cv2.getTrackbarPos("H High", window_name)
        s_low = cv2.getTrackbarPos("S Low", window_name)
        s_high = cv2.getTrackbarPos("S High", window_name)
        v_low = cv2.getTrackbarPos("V Low", window_name)
        v_high = cv2.getTrackbarPos("V High", window_name)

        lower = np.array([h_low, s_low, v_low])
        upper = np.array([h_high, s_high, v_high])

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)
        field = cv2.bitwise_and(image, image, mask=mask)

        cv2.imshow("Field Mask", mask)
        cv2.imshow("Field Extract", field)

    cv2.createTrackbar("H Low", window_name, segmenter.lower_green[0], 180, update)
    cv2.createTrackbar("H High", window_name, segmenter.upper_green[0], 180, update)
    cv2.createTrackbar("S Low", window_name, segmenter.lower_green[1], 255, update)
    cv2.createTrackbar("S High", window_name, segmenter.upper_green[1], 255, update)
    cv2.createTrackbar("V Low", window_name, segmenter.lower_green[2], 255, update)
    cv2.createTrackbar("V High", window_name, segmenter.upper_green[2], 255, update)

    cv2.imshow(window_name, image)
    update()

    print("\nChe do tuong tac (Interactive Mode)")
    print("  Dieu chinh trackbars de loc mau san bong")
    print("  Nhan 's' de luu va chay phan tich day du")
    print("  Nhan 'q' de thoat")

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            h_low = cv2.getTrackbarPos("H Low", window_name)
            h_high = cv2.getTrackbarPos("H High", window_name)
            s_low = cv2.getTrackbarPos("S Low", window_name)
            s_high = cv2.getTrackbarPos("S High", window_name)
            v_low = cv2.getTrackbarPos("V Low", window_name)
            v_high = cv2.getTrackbarPos("V High", window_name)
            segmenter.lower_green = np.array([h_low, s_low, v_low])
            segmenter.upper_green = np.array([h_high, s_high, v_high])
            print(f"\nDa luu HSV range: H=[{h_low}..{h_high}] S=[{s_low}..{s_high}] V=[{v_low}..{v_high}]")
            segmenter.process(image_path, output_dir)
            print("\nNhan 'q' de thoat, tiep tuc dieu chinh trackbars...")

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Field & Player Segmentation - Tach san bong va cau thu",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--image", type=str, default=None,
                        help="Duong dan den anh san bong (mac dinh: SoccerExample.png tren Desktop)")
    parser.add_argument("--output", type=str, default="output", help="Thu muc luu ket qua")
    parser.add_argument("--interactive", action="store_true", help="Che do tuong tac (trackbars)")
    parser.add_argument("--field-only", action="store_true", help="Chi xuat anh san bong")
    parser.add_argument("--players-only", action="store_true", help="Chi xuat anh cau thu")
    parser.add_argument("--h-low", type=int, default=None, help="Hue lower bound")
    parser.add_argument("--h-high", type=int, default=None, help="Hue upper bound")
    parser.add_argument("--s-low", type=int, default=None, help="Saturation lower bound")
    parser.add_argument("--s-high", type=int, default=None, help="Saturation upper bound")
    parser.add_argument("--v-low", type=int, default=None, help="Value lower bound")
    parser.add_argument("--v-high", type=int, default=None, help="Value upper bound")
    parser.add_argument("--video", type=str, default=None,
                        help="Duong dan den video can phan tich (thay vi --image)")
    parser.add_argument("--frame-step", type=int, default=1,
                        help="Chi phat hien cau thu moi N frame (mac dinh: 1 = moi frame)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Chi xu ly toi da N frame dau (mac dinh: toan bo video)")
    parser.add_argument("--no-show", action="store_true",
                        help="Khong hien thi cua so xem truoc")
    parser.add_argument("--no-save-video", action="store_true",
                        help="Khong luu video ket qua")
    parser.add_argument("--save-frames", action="store_true",
                        help="Luu tung frame ket qua ra file PNG")
    parser.add_argument("--no-log", action="store_true",
                        help="Khong ghi log so cau thu theo tung frame")
    parser.add_argument("--no-show-field", action="store_true",
                        help="Khong ve duong vien san bong tren video ket qua")
    parser.add_argument("--no-teams", action="store_true",
                        help="Khong phan loai cau thu theo 2 doi")
    parser.add_argument("--team-sample-frames", type=int, default=250,
                        help="So frame mau de hoc mau 2 doi (mac dinh: 250)")
    parser.add_argument("--no-tracking", action="store_true",
                        help="Tat tracking cau thu giua cac frames")
    parser.add_argument("--no-long-view", action="store_true",
                        help="Xu ly moi frame (khong loc long-view)")
    parser.add_argument("--long-view-ratio", type=float, default=0.5,
                        help="Nguong dien tich san de coi la long-view (mac dinh: 0.5)")

    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        image_path = os.path.expanduser("~/Desktop/SoccerExample.png")
        if not os.path.exists(image_path):
            print("Loi: Vui long cung cap --image path/to/soccer_image.jpg")
            return

    if not os.path.exists(image_path):
        print(f"Loi: Khong tim thay file '{image_path}'")
        print("Dung: python main.py --image path/to/soccer_image.jpg")
        return

    if args.interactive:
        interactive_mode(image_path, args.output)
        return

    segmenter = FieldPlayerSegmenter()

    if args.h_low is not None:
        segmenter.lower_green = np.array([args.h_low, args.s_low or 40, args.v_low or 40])
        segmenter.upper_green = np.array([args.h_high or 85, args.s_high or 255, args.v_high or 255])

    if args.video is not None:
        if not os.path.exists(args.video):
            print(f"Loi: Khong tim thay file video '{args.video}'")
            return
        if args.frame_step < 1:
            print("Loi: --frame-step phai >= 1")
            return
        segmenter.process_video(
            args.video,
            output_dir=args.output,
            frame_step=args.frame_step,
            max_frames=args.max_frames,
            show=not args.no_show,
            save_video=not args.no_save_video,
            save_frames=args.save_frames,
            players_log=not args.no_log,
            show_field=not args.no_show_field,
            classify_teams=not args.no_teams,
            team_sample_frames=args.team_sample_frames,
            tracking=not args.no_tracking,
            long_view_filter=not args.no_long_view,
            long_view_ratio=args.long_view_ratio,
        )
        return

    os.makedirs(args.output, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    image = cv2.imread(image_path)

    if args.field_only:
        print("Dang hoc mau san bong...")
        segmenter.learn_field_color(image)
        field_crop, _ = segmenter.extract_field(image)
        out = os.path.join(args.output, f"{base}_field.png")
        cv2.imwrite(out, field_crop)
        print(f"Da luu san bong: {out}")
    elif args.players_only:
        print("Dang hoc mau san bong...")
        segmenter.learn_field_color(image)
        field_mask = segmenter.get_field_mask(image)
        players, crops = segmenter.detect_players(image, field_mask)

        vis = image.copy()
        for p in players:
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

        out = os.path.join(args.output, f"{base}_players.png")
        cv2.imwrite(out, vis)
        print(f"Tim thay {len(players)} cau thu, da luu: {out}")
    else:
        segmenter.process(image_path, args.output)


if __name__ == "__main__":
    main()
