import os
from datetime import datetime
os.makedirs("Project_Results", exist_ok=True)
report = """
========================================
 AI-BASED AUTONOMOUS GLASS CLEANING ROBOT
========================================
1. CNN MODEL DETAILS
--------------------
Model: Convolutional Neural Network
Image Size: 128 x 128
Classes: Clean and Dirty
Framework: TensorFlow / Keras
2. CNN TEST PERFORMANCE
-----------------------
Test Images: 117
Accuracy: 88.89%
3. THRESHOLD COMPARISON
-----------------------
Threshold 0.50:
Dirty Recall: 74%
Dirty Images Missed: 12
Threshold 0.35:
Dirty Recall: 81%
Dirty Images Missed: 9
4. ROBOT SIMULATION
-------------------
Path Planning: Zigzag and BFS
Obstacle Avoidance: Implemented
Dirty Region Detection: Implemented
Cleaning Visualization: Implemented
5. TECHNOLOGIES
---------------
Python
TensorFlow
OpenCV
NumPy
Matplotlib
Scikit-learn
6. PROJECT TYPE
---------------
Software-based simulation.
No physical robot testing performed.
========================================
END OF REPORT
========================================
"""
file_path = "Project_Results/Final_Project_Report.txt"
with open(file_path, "w", encoding="utf-8") as file:
    file.write(report)
print("Final project report generated successfully!")
print("Saved at:", os.path.abspath(file_path))