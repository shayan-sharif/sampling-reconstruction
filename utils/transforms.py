import numpy as np
import cv2
from scipy.fft import fft2, fftshift

def compute_fft(img):
    f = fft2(img)
    return np.log(1 + np.abs(fftshift(f)))

def downsample(img, factor=2):
    return img[::factor, ::factor]

def apply_gaussian(img, ksize=5, sigma=1):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)
