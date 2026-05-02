import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import json
import os
import config

class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes=2): # Changed to binary classification
        super(LinearProbe, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        
    def forward(self, x):
        return self.linear(x)

def train_probe_for_layer(X_train, y_train, X_test, y_test, layer_idx):
    input_dim = X_train.shape[1]
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(config.DEVICE)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(config.DEVICE)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=config.PROBE_BATCH_SIZE, shuffle=True)
    
    model = LinearProbe(input_dim, num_classes=2).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.PROBE_LR, weight_decay=1e-4)
    
    print(f"\n--- Training Layer {layer_idx:02d} ---")
    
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
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:02d}/{config.PROBE_EPOCHS}], Loss: {avg_loss:.4f}")
            
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, predicted = torch.max(test_outputs.data, 1)
        correct = (predicted == y_test_t).sum().item()
        accuracy = correct / len(y_test)
        
    print(f"  >>> Layer {layer_idx:02d} Test Accuracy: {accuracy:.4f}")
    return accuracy

def train_and_evaluate(train_features, test_features, train_labels, test_labels):
    num_layers = len(train_features)
    layer_accuracies = []
    
    for layer_idx in range(num_layers):
        acc = train_probe_for_layer(
            train_features[layer_idx], train_labels, 
            test_features[layer_idx], test_labels, 
            layer_idx
        )
        layer_accuracies.append(acc)
        
    results_dict = {
        "model": config.MODEL_NAME,
        "accuracies": layer_accuracies
    }
    json_path = os.path.join(config.RESULTS_DIR, "probing_metrics.json")
    with open(json_path, "w") as f:
        json.dump(results_dict, f, indent=4)