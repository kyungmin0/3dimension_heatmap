import cv2
import numpy as np
from sklearn.cluster import DBSCAN


class ObjectKalman3D:
    """개별 객체(clean_id)의 3D 위치(X, Y, Z) 스무딩 및 T+1 미래 궤적 예측 칼만 필터"""
    def __init__(self, init_pos, dt=1.0 / 30.0):
        self.dt = dt
        # 상태 벡터: [X, Y, Z, vx, vy, vz]
        self.x = np.array([init_pos[0], init_pos[1], init_pos[2], 0.0, 0.0, 0.0], dtype=np.float32)

        # 상태 전이 행렬 (등속도 모델)
        self.F = np.eye(6, dtype=np.float32)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # 관측 행렬 (X, Y, Z 위치만 관측)
        self.H = np.zeros((3, 6), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.P = np.eye(6, dtype=np.float32) * 2.0
        self.Q = np.eye(6, dtype=np.float32) * 0.1  # 프로세스 노이즈
        self.R = np.eye(3, dtype=np.float32) * 0.8  # Depth 측정 오차 보정 노이즈
        self.missed_frames = 0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.missed_frames += 1
        return self.x[:3].copy()

    def update(self, z_pos):
        z = np.array(z_pos, dtype=np.float32)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.P = (np.eye(6, dtype=np.float32) - (K @ self.H)) @ self.P
        self.missed_frames = 0
        return self.x[:3].copy()

    def predict_future_trajectory(self, steps=15, step_dt=0.1):
        """향후 T+1 ~ T+N 시점(기본 1.5초 후까지)의 예상 3D 좌표 리스트 반환"""
        future_pts = []
        curr_pos = self.x[:3].copy()
        vel = self.x[3:6].copy()

        # 정지 객체 노이즈(미세 떨림)는 미래 궤적에서 제외
        speed = np.linalg.norm(vel)
        if speed < 0.3:  # 초속 0.3m 미만 정지 상태
            return future_pts

        for s in range(1, steps + 1):
            t = s * step_dt
            pred_pos = curr_pos + vel * t
            # 시간이 멀어질수록 가중치 감쇠 (1.0 -> 0.2)
            weight = max(0.2, 1.0 - (s / (steps + 2)))
            future_pts.append((pred_pos, weight))
        return future_pts


class Dynamic3DHeatmapEngine:
    """Kalman Filter(T+1 예측) + DBSCAN 클러스터링 + 3D 입체 히트맵 생성 엔진"""
    def __init__(self, fps=30.0, range_m=40.0, grid_size=400):
        self.dt = 1.0 / max(1.0, fps)
        self.range_m = range_m      # 자차 기준 반경 (-40m ~ +40m)
        self.grid_size = grid_size  # 히트맵 해상도 (400x400 격자)
        self.trackers = {}          # {clean_id: ObjectKalman3D}

        # 미리 가우시안 커널 생성 (고속 히트맵 누적용)
        k_size = 51
        sigma = 10.0
        ax = np.linspace(-(k_size // 2), k_size // 2, k_size)
        xx, yy = np.meshgrid(ax, ax)
        self.kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2)).astype(np.float32)
        self.k_half = k_size // 2

    def _world_to_grid(self, x, z):
        """실제 3D 좌표(X: 좌우, Z: 전후)를 히트맵 격자 인덱스(gx, gz)로 변환"""
        # X: -range_m ~ +range_m -> 0 ~ grid_size
        # Z: +range_m(전방) ~ -range_m(후방) -> 0 ~ grid_size
        gx = int(((x + self.range_m) / (2.0 * self.range_m)) * self.grid_size)
        gz = int(((self.range_m - z) / (2.0 * self.range_m)) * self.grid_size)
        return gx, gz

    def _add_gaussian_heat(self, heat_grid, x, z, weight):
        gx, gz = self._world_to_grid(x, z)
        if not (0 <= gx < self.grid_size and 0 <= gz < self.grid_size):
            return

        x1 = max(0, gx - self.k_half)
        y1 = max(0, gz - self.k_half)
        x2 = min(self.grid_size, gx + self.k_half + 1)
        y2 = min(self.grid_size, gz + self.k_half + 1)

        kx1 = x1 - (gx - self.k_half)
        ky1 = y1 - (gz - self.k_half)
        kx2 = kx1 + (x2 - x1)
        ky2 = ky1 + (y2 - y1)

        heat_grid[y1:y2, x1:x2] += self.kernel[ky1:ky2, kx1:kx2] * weight

    def update_and_render(self, detected_objects):
        """
        detected_objects: [{'id': clean_id, 'cls': cls_name, 'pos': (X, Y, Z)}, ...]
        return:
          heatmap_3d_view: 실시간 3D 투시 히트맵 이미지 (BGR)
          cluster_zones: DBSCAN으로 탐지된 위험 밀집 구역 리스트
        """
        active_ids = set()
        all_points_3d = []   # DBSCAN 및 히트맵 입력용 좌표 [(X, Y, Z, weight, is_human), ...]

        # 1. 기존 칼만 필터 예측 단계
        for obj_id, kf in list(self.trackers.items()):
            kf.predict()
            if kf.missed_frames > 30:  # 1초 이상 사라진 객체 제거
                del self.trackers[obj_id]

        # 2. 현재 프레임 관측치로 칼만 필터 업데이트 및 T+1 미래 궤적 추출
        for obj in detected_objects:
            obj_id = obj['id']
            cls_name = obj['cls']
            raw_pos = obj['pos']
            active_ids.add(obj_id)

            if obj_id not in self.trackers:
                self.trackers[obj_id] = ObjectKalman3D(raw_pos, dt=self.dt)
                smooth_pos = np.array(raw_pos, dtype=np.float32)
            else:
                smooth_pos = self.trackers[obj_id].update(raw_pos)

            # 보행자(human)는 차량보다 높은 기본 위험 가중치 부여
            is_human = (cls_name.lower() in ['human', 'person', 'pedestrian'])
            base_weight = 1.5 if is_human else 1.0

            # 현재 보정 위치 추가
            all_points_3d.append((smooth_pos[0], smooth_pos[1], smooth_pos[2], base_weight, is_human))

            # T+1 미래 예측 궤적 포인트 추가 (향후 1.5초)
            future_traj = self.trackers[obj_id].predict_future_trajectory(steps=12, step_dt=0.12)
            for f_pos, f_weight in future_traj:
                all_points_3d.append((f_pos[0], f_pos[1], f_pos[2], base_weight * f_weight * 0.7, is_human))

        # 3. DBSCAN 기반 비정형 '위험 밀집 구역' 클러스터링
        cluster_zones = []
        cluster_labels = []
        if len(all_points_3d) >= 2:
            coords_xz = np.array([[p[0], p[2]] for p in all_points_3d], dtype=np.float32)
            # 반경 2.5m 이내 밀집 시 동일 위험 구역 군집으로 정의
            db = DBSCAN(eps=2.5, min_samples=2).fit(coords_xz)
            cluster_labels = db.labels_

            unique_labels = set(cluster_labels)
            for lbl in unique_labels:
                if lbl == -1:
                    continue  # 노이즈(단독 객체) 제외
                mask = (cluster_labels == lbl)
                pts = coords_xz[mask]
                center_x, center_z = np.mean(pts, axis=0)
                radius = float(np.max(np.linalg.norm(pts - [center_x, center_z], axis=1))) + 1.5
                cluster_zones.append({
                    'cluster_id': int(lbl),
                    'center': (float(center_x), float(center_z)),
                    'radius': radius,
                    'point_count': int(np.sum(mask))
                })
        else:
            cluster_labels = [-1] * len(all_points_3d)

        # 4. 3D 히트맵 밀도 그리드 누적 (DBSCAN 군집 내부 포인트는 가중치 1.5배 증폭)
        heat_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for idx, (px, py, pz, w, is_human) in enumerate(all_points_3d):
            in_cluster = (cluster_labels[idx] != -1)
            final_weight = w * (1.5 if in_cluster else 1.0)
            self._add_gaussian_heat(heat_grid, px, pz, final_weight)

        # 5. 실시간 3D 투시(Isometric/Perspective 3D Elevation) 히트맵 렌더링
        heatmap_3d_view = self._render_3d_elevation_map(heat_grid, cluster_zones, detected_objects)
        return heatmap_3d_view, cluster_zones

    '''def _render_3d_elevation_map(self, heat_grid, cluster_zones, detected_objects):
        """밀도 높이에 따라 3D 입체 봉우리로 솟아오르는 실시간 3D 히트맵 뷰 생성"""
        norm_heat = np.clip(heat_grid / 2.5, 0.0, 1.0)
        heat_u8 = (norm_heat * 255).astype(np.uint8)
        color_map = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

        # 배경(열기 없는 구역)을 어두운 그리드 톤으로 처리
        bg_mask = heat_u8 < 15
        color_map[bg_mask] = (25, 25, 30)

        # 거리 격자선(10m 간격 원형 및 십자선) 그리기
        center = self.grid_size // 2
        for r_m in [10, 20, 30, 40]:
            r_px = int((r_m / self.range_m) * center)
            cv2.circle(color_map, (center, center), r_px, (70, 70, 80), 1)
        cv2.line(color_map, (center, 0), (center, self.grid_size), (70, 70, 80), 1)
        cv2.line(color_map, (0, center), (self.grid_size, center), (70, 70, 80), 1)

        # DBSCAN 위험 밀집 구역 경계 표시
        for zone in cluster_zones:
            zx, zz = self._world_to_grid(zone['center'][0], zone['center'][1])
            zr = int((zone['radius'] / self.range_m) * center)
            cv2.circle(color_map, (zx, zz), zr, (255, 255, 255), 2)
            cv2.putText(color_map, f"DANGER Z{zone['cluster_id']}", (zx - 30, max(15, zz - zr - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 자차(Ego Vehicle) 위치 표시 (중앙 흰색 삼각형)
        ego_pts = np.array([[center, center - 10], [center - 7, center + 8], [center + 7, center + 8]], np.int32)
        cv2.fillPoly(color_map, [ego_pts], (255, 255, 255))

        # 2D 히트맵 평면을 3D 비스듬한 시점(Perspective Warp)으로 변환 후 높이(Elevation) 돌출
        canvas_w, canvas_h = 640, 640
        canvas = np.full((canvas_h, canvas_w, 3), (18, 18, 22), dtype=np.uint8)

        src_pts = np.float32([[0, 0], [self.grid_size, 0], [self.grid_size, self.grid_size], [0, self.grid_size]])
        dst_pts = np.float32([[140, 180], [500, 180], [610, 560], [30, 560]])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)

        warped_base = cv2.warpPerspective(color_map, M, (canvas_w, canvas_h))
        warped_heat = cv2.warpPerspective(norm_heat, M, (canvas_w, canvas_h))

        # 열기(밀도)가 높은 픽셀을 위쪽(Y축 음의 방향)으로 최대 85픽셀 입체 돌출(3D Surface 효과)
        max_elevation = 85
        for y in range(canvas_h - 1, -1, -1):
            for x in range(0, canvas_w, 2):
                h_val = warped_heat[y, x]
                if h_val > 0.06:
                    elev = int(h_val * max_elevation)
                    top_y = max(0, y - elev)
                    col = warped_base[y, x]
                    # 입체 기둥(3D 히트맵 볼륨) 렌더링
                    cv2.line(canvas, (x, y), (x + 1, top_y), col.tolist(), 2)

        # 우측 상단 범례 및 상태 정보 표시
        cv2.putText(canvas, "3D Dynamic Risk Heatmap (Kalman T+1 & DBSCAN)", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Active Tracks: {len(detected_objects)} | Danger Clusters: {len(cluster_zones)}",
                    (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "FRONT (+Z)", (280, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        return canvas'''

    def _render_3d_elevation_map(self, heat_grid, cluster_zones, detected_objects):
        """직관적인 3D 투시 레이더 + 등고선 히트맵 + 미래 궤적 화살표 렌더링"""
        # 1. 히트맵 정규화 및 컬러맵 적용
        norm_heat = np.clip(heat_grid / 2.5, 0.0, 1.0)
        heat_u8 = (norm_heat * 255).astype(np.uint8)
        color_map = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)

        # 열기가 없는 배경은 깔끔한 다크 네이비 톤으로 설정
        bg_mask = heat_u8 < 12
        color_map[bg_mask] = (30, 26, 24)

        # 2. 선명한 거리 동심원(10m, 20m, 30m, 40m) 및 십자 방위선 그리기
        center = self.grid_size // 2
        for r_m in [10, 20, 30, 40]:
            r_px = int((r_m / self.range_m) * center)
            cv2.circle(color_map, (center, center), r_px, (95, 95, 110), 1, cv2.LINE_AA)
            cv2.putText(color_map, f"{r_m}m", (center + 4, center - r_px + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 180), 1, cv2.LINE_AA)

        cv2.line(color_map, (center, 0), (center, self.grid_size), (85, 85, 100), 1)
        cv2.line(color_map, (0, center), (self.grid_size, center), (85, 85, 100), 1)

        # 3. 개별 객체 위치 점 + Kalman Filter 미래 속도 방향 화살표 그리기
        for obj in detected_objects:
            obj_id = obj['id']
            ox, _, oz = obj['pos']
            gx, gz = self._world_to_grid(ox, oz)
            if 0 <= gx < self.grid_size and 0 <= gz < self.grid_size:
                # 객체 현재 위치 (흰 테두리 원)
                dot_col = (0, 140, 255) if obj['cls'].lower() in ['human', 'person'] else (0, 255, 120)
                cv2.circle(color_map, (gx, gz), 5, dot_col, -1, cv2.LINE_AA)
                cv2.circle(color_map, (gx, gz), 6, (255, 255, 255), 1, cv2.LINE_AA)

                # 미래 예상 이동 방향 화살표 (T+1 예측 시각화)
                if obj_id in self.trackers:
                    vel = self.trackers[obj_id].x[3:6]
                    if np.linalg.norm(vel) >= 0.3:
                        fx, fz = ox + vel[0] * 1.5, oz + vel[2] * 1.5
                        fgx, fgz = self._world_to_grid(fx, fz)
                        cv2.arrowedLine(color_map, (gx, gz), (fgx, fgz), (0, 255, 255), 2, tipLength=0.3)

        # 4. DBSCAN 위험 밀집 구역(Cluster) 점선/실선 경계 표시
        for zone in cluster_zones:
            zx, zz = self._world_to_grid(zone['center'][0], zone['center'][1])
            zr = int((zone['radius'] / self.range_m) * center)
            cv2.circle(color_map, (zx, zz), zr, (255, 255, 255), 2, cv2.LINE_AA)

        # 5. 자차(Ego Vehicle) 아이콘 (중앙 밝은 시안색 차량 표시)
        ego_pts = np.array([[center, center - 12], [center - 8, center + 10], [center + 8, center + 10]], np.int32)
        cv2.fillPoly(color_map, [ego_pts], (255, 220, 0))
        cv2.polylines(color_map, [ego_pts], True, (255, 255, 255), 1, cv2.LINE_AA)

        # 6. 3D 비스듬한 버드아이뷰(Perspective 3D Floor) 투영
        canvas_w, canvas_h = 720, 680
        canvas = np.full((canvas_h, canvas_w, 3), (20, 20, 25), dtype=np.uint8)

        src_pts = np.float32([[0, 0], [self.grid_size, 0], [self.grid_size, self.grid_size], [0, self.grid_size]])
        dst_pts = np.float32([[150, 140], [570, 140], [680, 610], [40, 610]])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_floor = cv2.warpPerspective(color_map, M, (canvas_w, canvas_h))

        # 7. 반투명 3D 위험도 등고선(Elevation Rings)으로 깔끔한 입체감 표현 (가림 현상 제거)
        warped_heat = cv2.warpPerspective(norm_heat, M, (canvas_w, canvas_h))
        overlay = warped_floor.copy()
        for level, lift in [(0.25, 12), (0.50, 24), (0.75, 36)]:
            mask = (warped_heat >= level).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt_lifted = cnt.copy()
                cnt_lifted[:, 0, 1] -= lift  # 위험도가 높을수록 위쪽으로 3D 층이 솟아오름
                col = (0, 255, 255) if level == 0.25 else ((0, 140, 255) if level == 0.50 else (0, 50, 255))
                cv2.drawContours(overlay, [cnt_lifted], -1, col, 2, cv2.LINE_AA)

        canvas = cv2.addWeighted(overlay, 0.85, warped_floor, 0.15, 0)

        # 8. 상단 타이틀 및 직관적인 범례(Legend) 추가
        cv2.putText(canvas, "3D Dynamic Risk Heatmap (Kalman T+1 & DBSCAN)", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Tracked Objects: {len(detected_objects)}  |  Danger Zones (DBSCAN): {len(cluster_zones)}",
                    (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 220, 255), 1, cv2.LINE_AA)

        # 방위 표시 및 범례
        cv2.putText(canvas, "FRONT (+Z)", (320, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "REAR (-Z)", (325, 635), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LEFT (-X)", (20, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, "RIGHT (+X)", (615, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)

        # 하단 색상/기호 범례
        cv2.circle(canvas, (30, 660), 5, (0, 255, 120), -1)
        cv2.putText(canvas, "Car", (42, 664), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.circle(canvas, (90, 660), 5, (0, 140, 255), -1)
        cv2.putText(canvas, "Human", (102, 664), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.arrowedLine(canvas, (165, 660), (190, 660), (0, 255, 255), 2, tipLength=0.4)
        cv2.putText(canvas, "T+1 Trajectory", (198, 664), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.circle(canvas, (335, 660), 6, (255, 255, 255), 2)
        cv2.putText(canvas, "DBSCAN Cluster", (348, 664), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        return canvas