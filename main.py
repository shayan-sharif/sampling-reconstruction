import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils import show_image, fourier_spectrum, downsample_image, upsample_image, apply_antialiasing

# Load the grayscale image
image = cv2.imread('images/input/lena_gray.png', cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError("Image not found. Please check the file path.")

# 1. Show original image
show_image(image, "Original Image")

# 2. Show its Fourier Spectrum
spectrum = fourier_spectrum(image)
show_image(spectrum, "Fourier Spectrum (Original)")

# 3. Downsample without any anti-aliasing filter
down_no_filter = downsample_image(image, factor=4)
show_image(down_no_filter, "Downsampled (No Anti-Aliasing)")

# 4. Apply anti-aliasing filter before downsampling
blurred = apply_antialiasing(image)
down_filtered = downsample_image(blurred, factor=4)
show_image(down_filtered, "Downsampled (With Anti-Aliasing)")

# 5. Upsample the filtered version
up_filtered = upsample_image(down_filtered, factor=4)
show_image(up_filtered, "Upsampled Image")

# 6. Show Fourier spectrum of the upsampled result
spectrum_up = fourier_spectrum(up_filtered)
show_image(spectrum_up, "Fourier Spectrum (Upsampled)")

print("✅ Sampling and reconstruction demo complete.")
