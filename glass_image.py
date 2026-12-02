import matplotlib.pyplot as plt
from PIL import Image

# Load the real glass image
image = Image.open("images/glass.jpeg")

# Display the image
plt.figure(figsize=(10, 6))

plt.imshow(image)

plt.title("Real Glass Surface")

plt.axis("off")

plt.show()