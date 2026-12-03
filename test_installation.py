
import numpy as np
import pandas as pd
import matplotlib
import sklearn
import scipy
import skfuzzy

print("CampusBot AI - Environment Check")
print("--------------------------------")

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-fuzzy: Successfully imported")

numbers = np.array([10, 20, 30, 40, 50])

print("\nNumPy Test:")
print("Array:", numbers)
print("Mean:", np.mean(numbers))

print("\nAll initial dependencies are working!")
