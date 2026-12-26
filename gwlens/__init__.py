"""
GWLENS 
@author : Sreekanth Harikumar
mail: sreekanth@camk.edu.pl
"""
__version__= "0.2.2"

#Importing solvers here to be accessed at the top-level

from .lens import microlensing
from .solver import  solver1d,solver2d,geometric
from .tdfstat import datagen,read_triggers



