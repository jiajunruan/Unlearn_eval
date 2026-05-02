import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import json
import os
import config
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes=4):
        super(LinearProbe, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        
    def forward(self, x):
        return self.linear(x)

class NonLinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes=4, hidden_dim=256, dropout_p=0.5):
        super(NonLinearProbe, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

# class QuadraticFormProbe(nn.Module):
#     def __init__(self, input_dim, num_classes=4):
#         super(QuadraticFormProbe, self).__init__()
#         # H is a learnable matrix for each class: shape (num_classes, input_dim, input_dim)
#         # For each class c, we compute: x @ H[c] @ x^T (a scalar)
#         self.H = nn.Parameter(torch.randn(num_classes, input_dim, input_dim) * 0.01)
        
#     def forward(self, x):
#         # x shape: (batch_size, input_dim)
#         # For each class c, compute x @ H[c] @ x^T
#         batch_size = x.shape[0]
#         output = torch.zeros(batch_size, self.H.shape[0], device=x.device, dtype=x.dtype)
        
#         # For each class c
#         for c in range(self.H.shape[0]):
#             # x @ H[c]: (batch_size, input_dim) @ (input_dim, input_dim) = (batch_size, input_dim)
#             xH = torch.matmul(x, self.H[c])  # (batch_size, input_dim)
#             # sum((x @ H[c]) * x, dim=1) = x @ H[c] @ x^T for each sample
#             quad_form = torch.sum(xH * x, dim=1)  # (batch_size,)
#             output[:, c] = quad_form
            
#         return output  # (batch_size, num_classes)
    
class QuadraticFormProbe(nn.Module):
    def __init__(self, d, num_classes=4):
        super().__init__()
        # The quadratic term: computes h^T A h
        self.quadratic = nn.Bilinear(d, d, num_classes, bias=False)
        # The linear term and bias: computes W^T h + b
        self.linear = nn.Linear(d, num_classes, bias=True)

    def forward(self, h):
        # h shape: (batch_size, d)
        return self.quadratic(h, h) + self.linear(h)

def train_probe_for_layer(X_train, y_train, X_test, y_test, layer_idx, verbose=True):
    input_dim = X_train.shape[1]
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(config.DEVICE)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(config.DEVICE)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=config.PROBE_BATCH_SIZE, shuffle=True)
    
    if config.PROBE_TYPE == "linear":
        model = LinearProbe(input_dim, num_classes=4).to(config.DEVICE)
        weight_decay = 1e-4
    elif config.PROBE_TYPE == "nonlinear":
        model = NonLinearProbe(input_dim, num_classes=4, hidden_dim=256, dropout_p=0.5).to(config.DEVICE)
        weight_decay = 1e-3 # Non-linear probes need stronger regularization to prevent overfitting
    elif config.PROBE_TYPE == "quadratic_form":
        model = QuadraticFormProbe(input_dim, num_classes=4).to(config.DEVICE)
        weight_decay = 1e-4 # Quadratic form has fewer parameters than MLP
        
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.PROBE_LR, weight_decay=weight_decay)
    
    if verbose:
        print(f"\n--- Training Layer {layer_idx:02d} ({config.PROBE_TYPE}) ---")
    
    for epoch in range(config.PROBE_EPOCHS):
        model.train()
        total_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(config.DEVICE), batch_y.to(config.DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)
            
        avg_loss = total_loss / len(train_dataset)
        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"  Epoch [{epoch+1:02d}/{config.PROBE_EPOCHS}], Loss: {avg_loss:.4f}")
            
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, predicted = torch.max(test_outputs.data, 1)
        correct = (predicted == y_test_t).sum().item()
        accuracy = correct / len(y_test)
        
    if verbose:
        print(f"  >>> Layer {layer_idx:02d} Test Accuracy: {accuracy:.4f}")
    
    return {"layer_idx": layer_idx, "accuracy": accuracy}

def train_and_evaluate(train_features, test_features, train_labels, test_labels):
    num_layers = len(train_features)
    
    print(f"\n{'='*60}")
    print(f"Starting parallel training of {num_layers} layers (max 8 parallel)")
    print(f"{'='*60}\n")
    
    # Use ThreadPoolExecutor to train up to 8 layers in parallel
    max_workers = min(8, num_layers)  # Train up to 8 layers in parallel
    layer_accuracies = {}
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all training tasks
        future_to_layer = {
            executor.submit(
                train_probe_for_layer,
                train_features[layer_idx], 
                train_labels,
                test_features[layer_idx], 
                test_labels,
                layer_idx,
                verbose=False  # Reduce console clutter during parallel training
            ): layer_idx 
            for layer_idx in range(num_layers)
        }
        
        # Collect results as they complete
        completed_count = 0
        for future in as_completed(future_to_layer):
            layer_idx = future_to_layer[future]
            try:
                result = future.result()
                layer_accuracies[result["layer_idx"]] = result["accuracy"]
                completed_count += 1
                print(f"[{completed_count}/{num_layers}] Layer {result['layer_idx']:02d} Test Accuracy: {result['accuracy']:.4f}")
            except Exception as e:
                print(f"Layer {layer_idx} training failed with error: {e}")
    
    # Sort accuracies by layer index
    sorted_accuracies = [layer_accuracies[i] for i in range(num_layers)]
    
    print(f"\n{'='*60}")
    print(f"Training completed for all {num_layers} layers")
    print(f"{'='*60}\n")
    
    # Save results
    results_dict = {
        "model": config.MODEL_NAME,
        "probe_type": config.PROBE_TYPE,
        "accuracies": sorted_accuracies
    }
    json_path = os.path.join(config.RESULTS_DIR, "probing_metrics.json")
    with open(json_path, "w") as f:
        json.dump(results_dict, f, indent=4)
    print(f"Results saved to {json_path}")