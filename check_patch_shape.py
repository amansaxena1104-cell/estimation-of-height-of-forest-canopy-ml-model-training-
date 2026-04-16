import numpy as np
import os

folder = "../patches"

files = os.listdir(folder)

sample = np.load(os.path.join(folder, files[0]))

print("Patch shape:", sample.shape)