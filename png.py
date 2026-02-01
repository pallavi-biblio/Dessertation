import matplotlib.image as mpimg
import numpy as np
import os

img_path = r"C:\Users\palla\Downloads\cognitive_fatigue\data\eye_images\open\img_01.png"

# Check if file exists first
if not os.path.exists(img_path):
    print("❌ File path does not exist. Check folder or filename.")
else:
    try:
        img = mpimg.imread(img_path)  # load image
        img_array = np.array(img)

        print("✅ Image loaded successfully")
        print("Image shape:", img_array.shape)
        print("Data type:", img_array.dtype)

    except Exception as e:
        print("❌ Error loading image:", e)




