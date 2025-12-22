# ================================================================================================================================
# LOGIC NHẬN DIỆN
def process_fire_logic(
    frame, motion_mask, mode="webcam", frame_count=0, fps=30, alert_times=None
):
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    if mode == "webcam":
        lower_fire = np.array([0, 120, 180])
        upper_fire = np.array([35, 255, 255])
        dilate_iter = 2
        extent_range = (0.15, 0.65)
        ratio_range = (0.3, 1.3)
        solidity_max = 0.88
    else:
        lower_fire = np.array([0, 70, 200])
        upper_fire = np.array([25, 255, 255])
        dilate_iter = 2
        extent_range = (0.2, 0.75)
        ratio_range = (0.4, 2.5)
        solidity_max = 1.1

    mask_color = cv2.inRange(hsv, lower_fire, upper_fire)
    thres = cv2.bitwise_and(mask_color, mask_color, mask=motion_mask)

    kernel = np.ones((5, 5), dtype="uint8")
    dilated = cv2.dilate(thres, kernel, iterations=dilate_iter)
    dilated_eroded = cv2.erode(dilated, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 150:
            x, y, w, h = cv2.boundingRect(contour)
            rect_area = w * h
            extent = float(area) / rect_area
            aspect_ratio = w / float(h)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0

            if (
                (extent_range[0] < extent < extent_range[1])
                and (ratio_range[0] < aspect_ratio < ratio_range[1])
                and (solidity < solidity_max)
            ):
                # Chữ cảnh báo màu đỏ hiển thị trên video
                color = (0, 0, 255)
                label = "Cảnh báo Cháy!"

                # Vẽ khung hình chữ nhật
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # Vẽ chữ Tiếng Việt
                frame = draw_vietnamese_text(frame, label, (x, y - 25), color)

                if alert_times is not None:
                    alert_time = frame_count / fps
                    alert_times.append(alert_time)
    return frame