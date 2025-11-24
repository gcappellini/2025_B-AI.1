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

# Use both x and t as features for each node
X_np = data[:, :2]  # shape (num_samples, 2), columns: x, t
y_np = data[:, 2]    # shape (num_samples,)


# Simple NN: input (x, t), output u
class Net(nn.Module):
	def __init__(self):
		super().__init__()
		self.fc = nn.Sequential(
			nn.Linear(2, 16),
			nn.ReLU(),
			nn.Linear(16, 1)
		)
	def forward(self, x):
		return self.fc(x)

model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()


# Split into train (80%) and test (20%)
num_samples = X_np.shape[0]
idx = np.arange(num_samples)
np.random.seed(0)
np.random.shuffle(idx)
split = int(0.8 * num_samples)
train_idx = idx[:split]
test_idx = idx[split:]

X_train = torch.tensor(X_np[train_idx], dtype=torch.float32)
y_train = torch.tensor(y_np[train_idx], dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_np[test_idx], dtype=torch.float32)
y_test = torch.tensor(y_np[test_idx], dtype=torch.float32).unsqueeze(1)

# Train loop (very simple)
for epoch in range(200):
	optimizer.zero_grad()
	pred = model(X_train)
	loss = loss_fn(pred, y_train)
	loss.backward()
	optimizer.step()
	if epoch % 50 == 0:
		print(f'Epoch {epoch}, Loss: {loss.item():.4f}')


model.eval()
# Evaluate on test set
with torch.no_grad():
    pred_test = model(X_test)
    test_loss = loss_fn(pred_test, y_test)
    print(f'Test Loss: {test_loss.item():.4f}')
	

with torch.no_grad():
	y_pred = model(X_test).squeeze().numpy()
	y_true = y_test.squeeze().numpy()
	x_plot = X_test[:,0].numpy()
	t_plot = X_test[:,1].numpy()

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Test plot', fontsize=16)
sc0 = axs[0].scatter(x_plot, t_plot, c=y_pred, cmap='viridis', s=8)
axs[0].set_title('GNN Prediction')
plt.colorbar(sc0, ax=axs[0])
sc1 = axs[1].scatter(x_plot, t_plot, c=y_true, cmap='viridis', s=8)
axs[1].set_title('MATLAB Ground Truth')
plt.colorbar(sc1, ax=axs[1])
sc2 = axs[2].scatter(x_plot, t_plot, c=np.abs(y_pred - y_true), cmap='hot', s=8)
axs[2].set_title('Absolute Error')
plt.colorbar(sc2, ax=axs[2])
for ax in axs:
	ax.set_xlabel('x')
	ax.set_ylabel('t')
plt.tight_layout()
plt.savefig('test_plot.png')
plt.show()






	

