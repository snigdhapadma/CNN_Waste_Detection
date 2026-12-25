# ** Waste Detection(Computer vision) ♻️

A waste detection project built using YOLO11 to identify waste objects in images. It compares two approaches: training from scratch and transfer learning.

# Features
- Detect waste objects in uploaded images
- Compare scratch-trained and transfer-learning models
- Display bounding boxes and confidence scores
- View detection summaries and object counts
  
# Technologies Used:
- Python
- YOLO11
- PyTorch
- Streamlit
- OpenCV
  
# Project Structure
  
project/
├── CNN_waste_detection_Project.ipynb
├── app.py
├── requirements.txt
└── models/
    ├── best_Scratch.pt
    └── best_transfer.pt
    
# Model Approaches
- From Scratch: YOLO11 model trained without pretrained weights.
- Transfer Learning: YOLO11 model initialized with pretrained weights and fine-tuned on the waste dataset.
- 
# Evaluation
Model performance can be compared using Precision, Recall, mAP50, and mAP50-95.
