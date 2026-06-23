@echo off
chcp 65001 >nul
call conda activate guang
set KMP_DUPLICATE_LIB_OK=TRUE
echo ============================================================
echo   口罩规范识别 - 实时推理
echo   Q=退出  S=截图  P=暂停
echo ============================================================
python scripts/detect_video.py --source 0
pause
