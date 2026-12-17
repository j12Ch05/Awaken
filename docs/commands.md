
# dataset_v1 - how it was made

Date: 2026-12-17      Made by: J
Source: Roboflow Universe yolov5-7gacb/drowsiness-detection-cntmz-izq7w, version 2 (CC BY 4.0)
Classes: 0 awake, 1 drowsy (no remapping)

1. Download (Colab, API key in Colab Secrets):
   <paste the roboflow download code you used, WITHOUT the key>
2. Audit:
   python audit_yolo_dataset.py /content/Drowsiness-Detection-2 --out audit_yolo_report.txt --sheet boxes_sheet.jpg
3. Check classes + write data yaml:
   python make_data_yaml.py /content/dataset_v1 --classes /content/classes.yaml
4. Counts (train/val/test, awake/drowsy): train 202/150, val 59/44, test 40/31
