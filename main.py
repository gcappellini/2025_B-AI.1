import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Load CSV 
data = np.loadtxt('matlab_bioheat_data.csv', delimiter=',')
coords = data[:, :2]  # x, t
values = data[:, 2]   # u_matlab

# Create chain graph with 100 nodes
G = nx.path_graph(100)

# Costruire una nn semplice: 2 input (x, t), hidden layers, 1 output (T predetta). allenarla su una parte dei dati di matlab (80%), e poi testarla sul resto dei dati (20%)




# 1) ready-to-go mlp: https://docs.pytorch.org/vision/main/generated/torchvision.ops.MLP.html 
# model = MLP etc etc

# 2) definire optimizer e loss function

#  3) definire dataset di train e test (80% train, 20% test)

#  4) training loop

# 5) validation e plot (calcolare errore sul test set, plot delle predizioni vs matlab)


