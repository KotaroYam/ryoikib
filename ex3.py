import cv2
from pathlib import Path
from ultralytics import YOLO
# test


# このプログラムと同じフォルダにある画像・モデル
base_dir = Path(__file__).parent

# PNG の場合は "ex1-26.png" に変更する
image_path = base_dir / "ex1-26.png"
model_path = base_dir / "best260408.pt"

# 学習済みモデルを読み込む
model = YOLO(str(model_path))

# モデルが検出できるクラスを表示
print("モデルのクラス一覧:", model.names)

target_class_name = "KG_helmet"

# クラス名に対応するIDを取得する
target_ids = [
    class_id
    for class_id, class_name in model.names.items()
    if class_name == target_class_name
]

# 青いヘルメットだけを検出
results = model.predict(
    source=str(image_path),
    conf=0.225,
    iou=0.5,
    imgsz=1280,
    classes=target_ids,
    verbose=False,
)

result = results[0]

# 元の画像をコピーして描画
img = result.orig_img.copy()

helmet_count = 0

for box in result.boxes:
    # 検出領域の座標
    x1, y1, x2, y2 = map(
        int, box.xyxy[0].cpu().tolist()
    )

    helmet_count += 1

    # 赤い長方形で囲む
    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        thickness=2,
    )

# 検出数を表示
cv2.putText(
    img,
    f"Blue helmets: {helmet_count}",
    (10, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    2,
    cv2.LINE_AA,
)

print(f"青いヘルメットの検出数: {helmet_count}")

# 結果を保存
output_path = base_dir / "ex1-26.png"

print(f"保存先: {output_path}")

# 結果を表示
cv2.imshow("Blue Helmet Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()