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

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_count += 1

    # 1フレームごとに推論
    results = model.predict(
        source=frame,
        conf=0.15,
        iou=0.60,
        imgsz=1280,
        classes=target_ids,
        verbose=False,
    )

    result = results[0]
    current_frame_helmet_count = 0  # 現フレームで有効検出されたヘルメット数

    # 青いヘルメットの領域を赤枠（thickness=2）で描画
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())

            # 画面外はみ出し防止
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            # 極小（ノイズ）ボックスを除外
            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue

            current_frame_helmet_count += 1

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                thickness=2,
            )

    # 30フレームごとに検出数をターミナルへ表示
    if frame_count % 30 == 0:
        print(f"フレーム {frame_count:04d} (約 {frame_count / fps:.1f} 秒時点): 検出ヘルメット数 = {current_frame_helmet_count}")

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