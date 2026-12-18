@echo off
cd /d %~dp0
E:\数据\算法\.venv\Scripts\python.exe -X utf8 crown_viewer.py E:\数据\算法\data\train\lower\01J24RCK\01J24RCK_lower.obj E:\数据\算法\data\train\upper\01J24RCK\01J24RCK_upper.obj E:\数据\算法\data\inference_out\crown\01J24RCK_lower_f33_gen.stl E:\数据\算法\data\crowns_verify\01J24RCK_lower_f33_gt.stl > E:\claude_tmp\crown_viewer.log 2>&1
