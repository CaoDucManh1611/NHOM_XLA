import cv2
import numpy as np
import gradio as gr
import os

# ==========================================
# PHẦN 1: LOGIC NHẬN DIỆN (Giữ nguyên)
# ==========================================
def process_fire_logic(frame, motion_mask):
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    
    lower_fire = np.array([0, 70, 200])  
    upper_fire = np.array([25, 255, 255])
    mask_color = cv2.inRange(hsv, lower_fire, upper_fire)

    thres = cv2.bitwise_and(mask_color, mask_color, mask=motion_mask)
    kernel = np.ones((5, 5), dtype='uint8') 
    dilated = cv2.dilate(thres, kernel, iterations=2) 
    dilated_eroded = cv2.erode(dilated, kernel, iterations=1) 
    
    contours, _ = cv2.findContours(dilated_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fire_exists = False
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 150:
            x, y, w, h = cv2.boundingRect(contour)
            rect_area = w * h
            extent = float(area) / rect_area
            aspect_ratio = w / float(h)
            
            if 0.2 < extent < 0.75 and 0.4 < aspect_ratio < 2.5:
                fire_exists = True
                color = (0, 0, 255)
                label = f"CANH BAO LUA! ({extent:.2f})" 
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
    return frame, fire_exists

# ==========================================
# PHẦN 2: XỬ LÝ VIDEO (Đã chỉnh sửa FPS)
# ==========================================
def process_video_upload(video_path):
    if video_path is None:
        return None

    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)

    OUTPUT_DIR = "output_files"
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR) 

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # --- THAY ĐỔI TẠI ĐÂY ---
    # Ép FPS đầu ra thấp xuống (Ví dụ: 10 FPS để nhìn rõ hơn)
    # Nếu muốn chậm nữa bạn có thể để 5
    fps_output = 20
    
    output_path = os.path.join(OUTPUT_DIR, "result_processed.mp4") 
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps_output, (width, height))

    frame_count = 0
    # Bước nhảy (Skip frame): Cứ mỗi 2 frame gốc thì lấy 1 frame để xử lý
    # Giúp giảm tốc độ xử lý và làm video đầu ra có cảm giác chậm lại
    process_every_n_frame = 2 

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Chỉ lấy các khung hình theo bước nhảy để ghi
            if frame_count % process_every_n_frame != 0:
                continue

            motion_mask = back_sub.apply(frame)

            # Ổn định BackgroundSubtractor
            if frame_count < 20:
                out.write(frame)
                continue
                
            kernel_motion = np.ones((3, 3), dtype='uint8')
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel_motion)

            processed_frame, _ = process_fire_logic(frame, motion_mask)
            out.write(processed_frame)
            
    except Exception as e:
        print(f"Loi: {e}")
    finally:
        cap.release()
        out.release()

    return output_path

# ==========================================
# PHẦN 3: GIAO DIỆN
# ==========================================
app = gr.Interface(
    fn=process_video_upload,
    inputs=gr.Video(label="Tải lên Video"), 
    outputs=gr.File(label="Tải kết quả (Video chậm)"), 
    title="Hệ thống Phát hiện Lửa - FPS Tối ưu"
)

if __name__ == "__main__":
    app.launch() 