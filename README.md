# AI-Based Autonomous Glass Cleaning Robot

A completely software-based academic prototype that demonstrates autonomous glass cleaning using computer vision and intelligent path planning.

## Features
- Upload glass/window images
- Image preprocessing
- Simple dirt-region detection using OpenCV
- Edge/obstacle indication
- Zig-zag coverage path planning
- Visual cleaning-path simulation
- Basic performance metrics

## Software Stack
- Python
- Streamlit
- OpenCV
- NumPy
- Pillow

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.

## Project Flow

Image/Video Input
→ Preprocessing
→ Dirt & Obstacle Detection
→ Intelligent Path Planning
→ Cleaning Simulation
→ Result

## Important academic note

This repository is a prototype implementation. It does not control a physical robot. The computer-vision detector is intentionally lightweight; a future version can use a labeled dataset and a trained object-detection/segmentation model for stronger dirt and obstacle detection.
