import cv2


# Load the glass image
image = cv2.imread("images/glass.jpeg")


# Check whether image was loaded
if image is None:
    print("Image not found!")
else:
    print("Image loaded successfully!")

    # Display image
    cv2.imshow("Glass Image", image)

    # Wait until a key is pressed
    cv2.waitKey(0)

    # Close the window
    cv2.destroyAllWindows()