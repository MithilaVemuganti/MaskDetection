import cv2
import os

# ==== CHANGE THIS PATH ====
base_path = "mask_dataset/images/train"  # change if needed
with_mask_path = os.path.join(base_path, "with_mask")
without_mask_path = os.path.join(base_path, "without_mask")

os.makedirs(with_mask_path, exist_ok=True)
os.makedirs(without_mask_path, exist_ok=True)

cap = cv2.VideoCapture(0)

with_count = len(os.listdir(with_mask_path))
without_count = len(os.listdir(without_mask_path))

print("Press 'M' to capture WITH MASK")
print("Press 'N' to capture WITHOUT MASK")
print("Press 'Q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()
    cv2.putText(display, f"With Mask: {with_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(display, f"Without Mask: {without_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Image Collector", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('m'):  # Capture with mask
        img_name = os.path.join(with_mask_path, f"mask_{with_count}.jpg")
        cv2.imwrite(img_name, frame)
        with_count += 1
        print(f"Saved WITH MASK image: {img_name}")

    elif key == ord('n'):  # Capture without mask
        img_name = os.path.join(without_mask_path, f"nomask_{without_count}.jpg")
        cv2.imwrite(img_name, frame)
        without_count += 1
        print(f"Saved WITHOUT MASK image: {img_name}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
