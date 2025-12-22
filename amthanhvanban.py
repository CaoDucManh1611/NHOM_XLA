import cv2
import numpy as np
import gradio as gr
import os
import moviepy.editor as mp
from pydub.generators import Sine
from PIL import Image, ImageDraw, ImageFont


# Tạo file âm thanh beef.wav nếu chưa có
def ensure_beep_file():
    if not os.path.exists("beep.wav"):
        beep = Sine(1000).to_audio_segment(duration=500)
        beep.export("beep.wav", format="wav")


ensure_beep_file()


# Hàm vẽ chữ tiếng Việt
def draw_vietnamese_text(img, text, pos, color, font_size=18):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # Dùng font Arial có sẵn trên Windows. Nếu lỗi, hãy tải file arial.ttf để cùng thư mục code
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    # Font dự phòng (không dấu) nếu không tìm thấy Arial
    except IOError:
        font = ImageFont.load_default()

    draw.text(pos, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)