import math
import cv2
from pathlib import Path
from ultralytics import YOLO


base_dir = Path(__file__).parent

video_path = base_dir / "ex5-26.mp4"
model_path = base_dir / "best260408.pt"
output_path = base_dir / "video_result.mp4"

if not video_path.is_file():
    raise FileNotFoundError(f"動画が見つかりません: {video_path}")
if not model_path.is_file():
    raise FileNotFoundError(f"モデルが見つかりません: {model_path}")

# 学習済みモデルを読み込む
model = YOLO(str(model_path))
print("モデルのクラス一覧:", model.names)

target_class_name = "KG_helmet"

# 対象クラスIDを取得
target_ids = [
    class_id
    for class_id, class_name in model.names.items()
    if class_name == target_class_name
]

if not target_ids:
    raise ValueError(
        f"クラス '{target_class_name}' が見つかりません: {model.names}"
    )

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise OSError(f"動画を開けません: {video_path}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

frame_count = 0

# 各追跡IDの前フレームの中心座標: {track_id: (cx, cy)}
prev_centers = {}
MOVEMENT_THRESHOLD = 4.0

# スナップ検出用の変数
stationary_streak = 0       # TEAM STATIONARY が連続したフレーム数
snap_frame_number = None    # 検出されたスナップのフレーム番号
snap_frame_time = None      # スナップ時の動画内秒数

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_count += 1

    # model.track() で追跡IDを付与
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.15,
        iou=0.60,
        imgsz=1280,
        classes=target_ids,
        verbose=False,
    )

    result = results[0]
    current_frame_helmet_count = 0
    moving_helmet_count = 0
    current_centers = {}

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())

            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue

            current_frame_helmet_count += 1
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            track_id = int(box.id[0].item()) if box.id is not None else None
            box_color = (0, 255, 0)

            if track_id is not None:
                if track_id in prev_centers:
                    prev_cx, prev_cy = prev_centers[track_id]
                    distance = math.hypot(cx - prev_cx, cy - prev_cy)

                    if distance >= MOVEMENT_THRESHOLD:
                        box_color = (0, 0, 255)
                        moving_helmet_count += 1

                current_centers[track_id] = (cx, cy)

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness=2)

    prev_centers = current_centers

    # チーム状態の判定
    if moving_helmet_count >= 3:
        status_text = "TEAM MOVING"
        text_color = (0, 0, 255)
    else:
        status_text = "TEAM STATIONARY"
        text_color = (0, 255, 0)

    if status_text == "TEAM STATIONARY":
        stationary_streak += 1
    elif status_text == "TEAM MOVING":
        # 30フレーム（1秒）以上静止が継続し、かつ今回が最初のスナップ検出である場合
        if stationary_streak >= 30 and snap_frame_number is None:
            snap_frame_number = frame_count
            snap_frame_time = frame_count / fps
            print("=" * 60)
            print(f"★ スナップ検出！")
            print(f"  スナップしたフレーム: {snap_frame_number}")
            print(f"  スナップ時刻: 約 {snap_frame_time:.2f} 秒 (静止継続フレーム数: {stationary_streak})")
            print("=" * 60)
        stationary_streak = 0

    # 画面右上にチーム状態を表示
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(status_text, font, font_scale, thickness)
    text_x = width - text_w - 20
    text_y = 45

    cv2.putText(frame, status_text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, status_text, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)

    # スナップが検出済みであれば、画面左上にスナップフレーム情報を常時表示
    if snap_frame_number is not None:
        snap_msg = f"SNAP AT FRAME: {snap_frame_number} ({snap_frame_time:.2f}s)"
        cv2.putText(frame, snap_msg, (20, 45), font, 0.9, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, snap_msg, (20, 45), font, 0.9, (0, 165, 255), thickness, cv2.LINE_AA)  # オレンジ色

    if frame_count % 30 == 0:
        print(f"フレーム {frame_count:04d}: 検出={current_frame_helmet_count}, 移動(赤)={moving_helmet_count} | 状態={status_text} (静止継続={stationary_streak})")

    writer.write(frame)
    cv2.imshow("Blue Helmet Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("ユーザーにより中断されました。")
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("-" * 60)
print(f"総処理フレーム数: {frame_count}")
if snap_frame_number is not None:
    print(f"【最終結果】スナップしたフレーム番号: {snap_frame_number} (約 {snap_frame_time:.2f} 秒時点)")
else:
    print("【最終結果】条件を満たすスナップは検出されませんでした（30フレーム以上の静止継続がありませんでした）。")
print(f"保存先: {output_path}")