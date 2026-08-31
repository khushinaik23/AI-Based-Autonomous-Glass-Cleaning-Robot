import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="AI Glass Cleaning Robot", page_icon="🤖", layout="wide")

def detect_regions(img):
    # Simple software prototype: darker/high-contrast regions are treated as dirt.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dirt = cv2.threshold(blur, 145, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((5, 5), np.uint8)
    dirt = cv2.morphologyEx(dirt, cv2.MORPH_OPEN, kernel)
    dirt = cv2.morphologyEx(dirt, cv2.MORPH_CLOSE, kernel)

    # Edge regions are used as a simple obstacle/frame indication.
    edges = cv2.Canny(blur, 80, 160)
    return dirt, edges

def make_path(h, w, spacing=35):
    path = []
    y = spacing // 2
    left, right = spacing // 2, w - spacing // 2
    direction = 1
    while y < h:
        if direction == 1:
            path += [(left, y), (right, y)]
        else:
            path += [(right, y), (left, y)]
        y += spacing
        direction *= -1
    return path

def draw_path(img, path):
    out = img.copy()
    for i in range(len(path)-1):
        cv2.line(out, path[i], path[i+1], (20, 100, 255), 3)
    for x, y in path:
        cv2.circle(out, (x, y), 3, (0, 255, 0), -1)
    return out

st.title("AI-Based Autonomous Glass Cleaning Robot")
st.caption("Software-only prototype | Computer Vision + Intelligent Path Planning")

uploaded = st.file_uploader("Upload a glass-surface image", type=["jpg", "jpeg", "png"])

if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    img = np.array(pil)
    h, w = img.shape[:2]

    dirt, edges = detect_regions(img)
    dirt_pixels = int(np.count_nonzero(dirt))
    total_pixels = h * w
    dirt_pct = min(100, dirt_pixels / total_pixels * 100)

    path = make_path(h, w, max(25, min(55, w // 18)))
    result = draw_path(img, path)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Input")
        st.image(img, use_container_width=True)
    with c2:
        st.subheader("Detection + Planned Path")
        st.image(result, use_container_width=True)

    st.subheader("Analysis")
    a, b, c = st.columns(3)
    a.metric("Estimated Dirty Area", f"{dirt_pct:.1f}%")
    b.metric("Path Points", len(path))
    b.metric("Coverage Strategy", "Zig-Zag")
    c.metric("Status", "Ready for Simulation")

    st.progress(min(1.0, len(path) / max(1, (h // 35) * 2)))
    st.info("This prototype uses image processing and a deterministic coverage-path planner. For a final academic version, a trained dirt/obstacle detection model can replace the threshold-based detector.")
else:
    st.info("Upload a glass/window image to start the virtual cleaning analysis.")
    st.markdown("""
    **Workflow:**  
    Image/Video Input → Preprocessing → Dirt & Obstacle Detection → Path Planning → Cleaning Simulation → Result
    """)
