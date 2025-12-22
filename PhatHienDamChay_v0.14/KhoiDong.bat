@echo off
title HE THONG CANH BAO CHAY TU DONG

:: Kiem tra xem da co moi truong ao chua, neu chua thi tao moi
if not exist MoiTruongAo (
    echo Phat hien lan chay dau tien. Dang tao moi truong ao...
    python -m venv MoiTruongAo
)

:: Kiem tra va cai dat/cap nhat thu vien tu ThuVien.txt
echo Dang kiem tra va cap nhat cac thu vien can thiet...
echo ----------------------------------------------------------------------------------------------------

.\MoiTruongAo\Scripts\pip install -r ThuVien.txt

echo ----------------------------------------------------------------------------------------------------
echo Cap nhat thu vien hoan tat.

:: Chay chuong trinh
echo Dang khoi dong He Thong Canh Bao Chay Tu Dong...
echo ----------------------------------------------------------------------------------------------------

:: Chay file PhatHienChay.py
.\MoiTruongAo\Scripts\python PhatHienChay.py

:: Giu man hinh khong bi tat de xem neu co loi
pause