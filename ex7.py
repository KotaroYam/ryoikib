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

# 各追跡IDの前フレームの中心座標を保持する辞書: {track_id: (cx, cy)}
prev_centers = {}

# 移動距離のしきい値（ピクセル）
MOVEMENT_THRESHOLD = 4.0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_count += 1

    # model.track() で追跡IDを付与（persist=True でフレーム間のIDを保持）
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
    moving_helmet_count = 0  # 赤枠（移動中）のヘルメット数をカウント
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

            # 現在の中心座標
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # 追跡IDを取得
            track_id = (
                int(box.id[0].item())
                if box.id is not None
                else None
            )

            # 色の初期値: 緑枠 (BGR: 0, 255, 0)
            box_color = (0, 255, 0)

            if track_id is not None:
                # 前フレームに同じIDが存在する場合、移動距離を計算
                if track_id in prev_centers:
                    prev_cx, prev_cy = prev_centers[track_id]
                    distance = math.hypot(cx - prev_cx, cy - prev_cy)

                    # 4ピクセル以上移動していれば赤枠
                    if distance >= MOVEMENT_THRESHOLD:
                        box_color = (0, 0, 255)
                        moving_helmet_count += 1

                current_centers[track_id] = (cx, cy)

            # 枠を描画
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                thickness=2,
            )

    # 前フレーム情報の更新
    prev_centers = current_centers

    # 画面右上に表示するチーム状態文字列の判定
    if moving_helmet_count >= 3:
        status_text = "TEAM MOVING"
        text_color = (0, 0, 255)      # 赤色
    else:
        status_text = "TEAM STATIONARY"
        text_color = (0, 255, 0)      # 緑色

    # 文字列の幅・高さを計算して右上にぴったり配置
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(status_text, font, font_scale, thickness)

    # 右端から20px、上端から40pxの位置
    text_x = width - text_w - 20
    text_y = 45

    # 読み取りやすいよう文字背景に半透明黒帯または縁取りを描画
    cv2.putText(
        frame,
        status_text,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),        # 黒フチ
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        status_text,
        (text_x, text_y),
        font,
        font_scale,
        text_color,       # 本体の色
        thickness,
        cv2.LINE_AA,
    )


    if frame_count % 30 == 0:
        print(f"フレーム {frame_count:04d} (約 {frame_count / fps:.1f} 秒時点): 検出={current_frame_helmet_count}, 移動中(赤)={moving_helmet_count} -> {status_text}")

    writer.write(frame)
    cv2.imshow("Blue Helmet Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("ユーザーにより中断されました。")
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print(f"処理完了: {frame_count} フレーム")
print(f"保存先: {output_path}")