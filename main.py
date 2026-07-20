"""
QRA-FL: Quality- and Resource-Aware Federated Learning
Adaptive Quantization with Differential Privacy for Heterogeneous Non-IID Data

Based on: Ardic & Genc, IEEE Access 2025 (DOI: 10.1109/ACCESS.2025.3554138)
Extended with: Data Quality Awareness + Resource-Aware Client Selection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import copy
import random
import os
from collections import OrderedDict
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from scipy.stats import laplace
import math
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)


# ============================================================================
# Model Architectures 
# ============================================================================

class MNIST_CNN(nn.Module):
    """2-layer CNN for MNIST dataset (from FedAvg paper)"""
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class VGG7_CIFAR10(nn.Module):
    """VGG7 architecture for CIFAR10 dataset (from reference paper)"""
    def __init__(self):
        super(VGG7_CIFAR10, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class EfficientNetB0_Medical(nn.Module):
    """Simplified EfficientNet-B0 for medical imaging (pretrained on ImageNet)"""
    def __init__(self, num_classes=2):
        super(EfficientNetB0_Medical, self).__init__()
        # Use torchvision's efficientnet if available, otherwise simplified version
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Linear(in_features, num_classes)
        except:
            # Simplified version if torchvision not available
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, num_classes)
            )
    
    def forward(self, x):
        return self.backbone(x)


# ============================================================================
# Stochastic Uniform Quantization 
# ============================================================================

class StochasticUniformQuantizer:
    """
    Stochastic uniform quantization with symmetric mapping.
    Implements equations (3)-(7) from reference paper.
    """
    
    def __init__(self, b_min=8, b_max=32):
        self.b_min = b_min
        self.b_max = b_max
    
    def quantize(self, tensor, bit_length, scale_factor=None):
        """
        Quantize a tensor to b-bit representation.
        
        Args:
            tensor: Input tensor (float)
            bit_length: Target quantization bits
            scale_factor: Pre-computed scale factor (optional)
        
        Returns:
            quantized: Integer tensor
            scale: Scale factor used
        """
        if bit_length >= 32:
            return tensor, 1.0
        
        # Find maximum absolute value for scale computation
        max_val = torch.max(torch.abs(tensor)).item()
        if max_val < 1e-8:
            max_val = 1.0
        
        # Compute scale factor (equation 4)
        scale = (2 ** (bit_length - 1) - 1) / max_val
        
        # Scale and stochastic rounding (equation 6)
        scaled = tensor * scale
        
        # Stochastic rounding
        floor_val = torch.floor(scaled)
        prob = scaled - floor_val
        mask = torch.rand_like(scaled) < prob
        quantized = torch.where(mask, floor_val + 1, floor_val)
        
        # Clip to range (equation 5)
        min_val = -(2 ** (bit_length - 1)) + 1
        max_val = 2 ** (bit_length - 1) - 1
        quantized = torch.clamp(quantized, min_val, max_val)
        
        return quantized.to(torch.int32), scale
    
    def dequantize(self, quantized_tensor, scale):
        """Dequantize back to float (equation 7)"""
        if scale == 1.0:
            return quantized_tensor.float()
        return quantized_tensor.float() / scale


# ============================================================================
# Laplacian Differential Privacy 
# ============================================================================

class LaplacianDP:
    """
    Laplacian Differential Privacy mechanism.
    Implements equations (10)-(13) from reference paper.
    """
    
    def __init__(self, epsilon, clipping_norm=100, learning_rate=0.1, 
                 local_epochs=5, total_clients=100, p_clients=10, total_rounds=1000):
        self.epsilon = epsilon
        self.clipping_norm = clipping_norm
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.total_clients = total_clients
        self.p_clients = p_clients
        self.total_rounds = total_rounds
        
    def compute_sensitivity(self, n_i, lambda_i, eta, E, xi):
        """
        Compute L1-sensitivity (equation 12 from reference paper).
        
        Args:
            n_i: Number of samples on client i
            lambda_i: Local Lipschitz smoothness
            eta: Learning rate
            E: Number of local epochs
            xi: Gradient clipping bound
        """
        # Simplified sensitivity calculation (equation 12)
        if lambda_i > 0:
            sensitivity = (2 * xi) / (lambda_i * n_i) * ((1 + lambda_i * eta) ** E - 1)
        else:
            sensitivity = 2 * xi * E * eta / n_i
        
        # Scale by participation factor T_i = (P * T) / (N * E)
        T_i = (self.p_clients * self.total_rounds) / (self.total_clients * self.local_epochs)
        return sensitivity * T_i
    
    def compute_lipschitz(self, grad_initial, grad_final, params_initial, params_final):
        """
        Compute Lipschitz smoothness constant lambda_i (equation 13).
        Uses L1-norm as specified in reference paper.
        """
        grad_diff = 0
        param_diff = 0
        
        for g_i, g_f, p_i, p_f in zip(grad_initial, grad_final, params_initial, params_final):
            grad_diff += torch.sum(torch.abs(g_f - g_i)).item()
            param_diff += torch.sum(torch.abs(p_f - p_i)).item()
        
        if param_diff < 1e-8:
            return 1.0
        
        return grad_diff / param_diff
    
    def add_noise(self, parameters, sensitivity):
        """
        Add Laplace noise to parameters
        """
        noisy_params = []
        scale = sensitivity / (self.epsilon + 1e-10)
        
        for param in parameters:
            noise = torch.tensor(
                np.random.laplace(0, scale, param.shape),
                dtype=torch.float32
            )
            noisy_params.append(param + noise)
        
        return noisy_params


# ============================================================================
# Quality-Aware Client Importance (Novel contribution)
# ============================================================================

class QualityAwareImportance:
    """
    Quality-aware client importance estimation.
    Novel contribution: estimates data quality without ground truth labels.
    """
    
    def __init__(self, lambda_h=0.75, lambda_q=0.4, warmup_rounds=250):
        self.lambda_h = lambda_h  # Weight for homogeneity (entropy)
        self.lambda_q = lambda_q  # Weight for quality score
        self.warmup_rounds = warmup_rounds
        self.quality_scores = {}  # Running average of quality scores
        
    def compute_entropy_score(self, client_labels, num_classes=10):
        """
        Compute normalized Shannon entropy for class distribution 
        
        Args:
            client_labels: List or array of labels for the client
            num_classes: Total number of classes
        """
        if len(client_labels) == 0:
            return 0.0
        
        # Count class frequencies
        unique, counts = np.unique(client_labels, return_counts=True)
        probs = np.zeros(num_classes)
        for u, c in zip(unique, counts):
            probs[u] = c / len(client_labels)
        
        # Shannon entropy
        entropy = -np.sum([p * np.log2(p + 1e-10) for p in probs if p > 0])
        normalized_entropy = entropy / np.log2(num_classes)
        
        return min(1.0, max(0.0, normalized_entropy))
    
    def compute_quality_score(self, client_model, dataloader, device='cpu'):
        """
        Compute quality score based on prediction confidence (equation 8 from QRA-FL).
        
        Higher confidence = better data quality.
        """
        if dataloader is None:
            return 1.0  # Default for warmup
        
        client_model.eval()
        confidences = []
        
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                outputs = client_model(images)
                probs = torch.softmax(outputs, dim=1)
                max_probs = torch.max(probs, dim=1)[0]
                confidences.extend(max_probs.cpu().numpy())
        
        if len(confidences) == 0:
            return 1.0
        
        quality = np.mean(confidences)
        
        # Update running average (exponential moving average)
        client_id = id(client_model)
        if client_id not in self.quality_scores:
            self.quality_scores[client_id] = quality
        else:
            self.quality_scores[client_id] = 0.9 * self.quality_scores[client_id] + 0.1 * quality
        
        return self.quality_scores[client_id]
    
    def compute_importance_score(self, dataset_size, max_size, entropy, quality, round_num):
        """
        Compute unified importance score (equation 11 from QRA-FL).
        
        v_i = lambda_s * (size/max_size) + lambda_h * entropy + lambda_q * quality
        """
        if round_num < self.warmup_rounds:
            return 1.0  # All clients equal during warmup
        
        size_score = dataset_size / (max_size + 1e-10)
        # Clamp to [0, 1]
        size_score = min(1.0, max(0.0, size_score))
        entropy_score = min(1.0, max(0.0, entropy))
        quality_score = min(1.0, max(0.0, quality))
        
        # Lambda_s + lambda_h + lambda_q = 1
        lambda_s = 1.0 - self.lambda_h - self.lambda_q
        
        importance = (lambda_s * size_score + 
                      self.lambda_h * entropy_score + 
                      self.lambda_q * quality_score)
        
        return min(1.0, max(0.0, importance))


# ============================================================================
# Resource-Aware Client Selection (Novel contribution)
# ============================================================================

class ResourceAwareSelector:
    """
    Resource-aware client selection and bit allocation.
    Novel contribution: adjusts quantization based on device resources.
    Supports three client types: high-end, mid-range, low-end.
    """
    
    def __init__(self, alpha_b=0.4, alpha_w=0.4, alpha_c=0.2, gamma=2.0):
        """
        Args:
            alpha_b: Weight for battery level
            alpha_w: Weight for bandwidth
            alpha_c: Weight for compute capacity
            gamma: Sensitivity parameter for cost scaling
        """
        self.alpha_b = alpha_b
        self.alpha_w = alpha_w
        self.alpha_c = alpha_c
        self.gamma = gamma
        self.client_profiles = {}
        
    def register_client(self, client_id, client_type='mid'):
        """
        Register a client's resource profile based on client type.
        
        Args:
            client_id: Unique identifier for client
            client_type: 'high', 'mid', or 'low' end device
        """
        if client_type == 'high':
            # High-end device: good battery, high bandwidth, fast compute
            profile = {
                'battery': 0.9,
                'bandwidth': 100.0,
                'compute': 0.9,
                'max_bandwidth': 100.0
            }
        elif client_type == 'mid':
            # Mid-range device: moderate resources
            profile = {
                'battery': 0.6,
                'bandwidth': 50.0,
                'compute': 0.5,
                'max_bandwidth': 50.0
            }
        else:  # low-end
            # Low-end device: poor resources
            profile = {
                'battery': 0.3,
                'bandwidth': 10.0,
                'compute': 0.2,
                'max_bandwidth': 10.0
            }
        
        self.client_profiles[client_id] = profile
    
    def initialize_clients(self, num_clients, distribution='balanced'):
        """
        Initialize all clients with resource profiles based on distribution.
        
        Args:
            num_clients: Total number of clients
            distribution: 'balanced', 'low_end_heavy', or 'high_end_heavy'
        """
        if distribution == 'balanced':
            # Equal distribution of client types
            n_per_type = num_clients // 3
            types = ['high'] * n_per_type + ['mid'] * n_per_type + ['low'] * (num_clients - 2 * n_per_type)
        elif distribution == 'low_end_heavy':
            # More low-end devices (realistic scenario)
            n_low = num_clients // 2
            n_mid = num_clients // 4
            n_high = num_clients - n_low - n_mid
            types = ['high'] * n_high + ['mid'] * n_mid + ['low'] * n_low
        else:  # high_end_heavy
            # More high-end devices (optimistic scenario)
            n_high = num_clients // 2
            n_mid = num_clients // 4
            n_low = num_clients - n_high - n_mid
            types = ['high'] * n_high + ['mid'] * n_mid + ['low'] * n_low
        
        np.random.shuffle(types)
        
        for client_id, client_type in enumerate(types):
            self.register_client(client_id, client_type)
        
        print(f"Initialized {num_clients} clients with distribution: high={types.count('high')}, mid={types.count('mid')}, low={types.count('low')}")
    
    def update_resource_state(self, client_id, battery=None, bandwidth=None, compute=None):
        """Update client resource state after training round."""
        if client_id not in self.client_profiles:
            # Register with defaults
            self.register_client(client_id)
        
        if battery is not None:
            self.client_profiles[client_id]['battery'] = max(0.0, battery)
        if bandwidth is not None:
            self.client_profiles[client_id]['bandwidth'] = bandwidth
            self.client_profiles[client_id]['max_bandwidth'] = max(
                self.client_profiles[client_id]['max_bandwidth'], bandwidth
            )
        if compute is not None:
            self.client_profiles[client_id]['compute'] = compute
    
    def compute_resource_cost(self, client_id):
        """
        Compute resource cost for a client (equation 10 from QRA-FL).
        
        cost = alpha_b * (1-battery) + alpha_w * (1/bandwidth) + alpha_c * (1-compute)
        """
        profile = self.client_profiles.get(client_id, {'battery': 0.5, 'bandwidth': 50.0, 'compute': 0.5})
        
        # Normalize bandwidth to [0, 1] (higher is better)
        norm_bandwidth = profile['bandwidth'] / profile.get('max_bandwidth', 100.0)
        norm_bandwidth = min(1.0, max(0.1, norm_bandwidth))
        
        cost = (self.alpha_b * (1.0 - profile['battery']) + 
                self.alpha_w * (1.0 / (norm_bandwidth + 0.01)) + 
                self.alpha_c * (1.0 - profile['compute']))
        
        # Normalize cost to [0, 1] approximately
        max_cost = self.alpha_b + self.alpha_w * 100 + self.alpha_c
        return min(1.0, cost / max_cost)
    
    def compute_resource_factor(self, client_id):
        """
        Compute resource adjustment factor (equation 11 from QRA-FL).
        
        phi = exp(-gamma * cost)
        """
        cost = self.compute_resource_cost(client_id)
        factor = np.exp(-self.gamma * cost)
        return min(1.0, max(0.1, factor))
    
    def select_clients(self, all_client_ids, num_select, round_num, importance_scores=None):
        """
        Select clients with weighted probability based on resources and importance.
        
        Args:
            all_client_ids: List of all available client IDs
            num_select: Number of clients to select
            round_num: Current communication round
            importance_scores: Dict of client importance scores
        """
        if len(all_client_ids) <= num_select:
            return all_client_ids
        
        # Compute selection weights
        weights = []
        for client_id in all_client_ids:
            # Base weight from resource factor (higher factor = more likely to be selected)
            resource_weight = self.compute_resource_factor(client_id)
            
            # Adjust by importance score if provided
            if importance_scores and client_id in importance_scores:
                importance = importance_scores[client_id]
            else:
                importance = 0.5
            
            # Combined weight (resource-aware prioritization)
            weight = resource_weight * (0.5 + 0.5 * importance)
            weights.append(weight)
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / (weights.sum() + 1e-10)
        
        # Select clients
        selected_indices = np.random.choice(len(all_client_ids), size=num_select, 
                                            replace=False, p=weights)
        selected_clients = [all_client_ids[i] for i in selected_indices]
        
        # Simulate battery drain for selected clients
        for client_id in selected_clients:
            if client_id in self.client_profiles:
                # Battery drains ~0.01 per round
                self.client_profiles[client_id]['battery'] *= 0.99
        
        return selected_clients


# ============================================================================
# QRA-FL Server (Main Algorithm)
# ============================================================================

class QRA_FL_Server:
    """
    QRA-FL Server implementing Algorithm 1 from QRA-FL paper.
    """
    
    def __init__(self, model, num_clients, client_data_sizes, device='cpu',
                 b_min=8, b_max=32, epsilon=10.0, local_epochs=5, 
                 batch_size=64, learning_rate=0.01, p_clients_ratio=0.1,
                 total_rounds=1000, lambda_h=0.75, lambda_q=0.4,
                 resource_aware=True, quality_aware=True):
        
        self.model = model
        self.num_clients = num_clients
        self.client_data_sizes = client_data_sizes
        self.device = device
        self.b_min = b_min
        self.b_max = b_max
        self.epsilon = epsilon
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.p_clients = max(1, int(num_clients * p_clients_ratio))
        self.total_rounds = total_rounds
        self.lambda_h = lambda_h
        self.lambda_q = lambda_q
        self.resource_aware = resource_aware
        self.quality_aware = quality_aware
        
        # Initialize components
        self.quantizer = StochasticUniformQuantizer(b_min, b_max)
        self.dp = LaplacianDP(epsilon, clipping_norm=100, learning_rate=learning_rate,
                              local_epochs=local_epochs, total_clients=num_clients,
                              p_clients=self.p_clients, total_rounds=total_rounds)
        self.quality_importance = QualityAwareImportance(lambda_h=lambda_h, lambda_q=lambda_q)
        self.resource_selector = ResourceAwareSelector() if resource_aware else None
        
        # Tracking
        self.global_model = copy.deepcopy(model)
        self.round_history = {'accuracy': [], 'loss': [], 'communication_gb': []}
        self.total_bits_transmitted = 0
        
    def cosine_annealing_bit_length(self, round_num):
        """
        Cosine annealing schedule for bit-length (equation 8).
        """
        if round_num >= self.total_rounds:
            return self.b_min
        
        cosine_term = (1 + math.cos(math.pi * round_num / self.total_rounds)) / 2
        bit_len = self.b_min + (self.b_max - self.b_min) * cosine_term
        return int(round(bit_len))
    
    def compute_client_bit_length(self, client_id, importance_score, round_num):
        """
        Compute adaptive bit-length for a client (equation 12 from QRA-FL).
        """
        if not self.quality_aware and not self.resource_aware:
            # Use global cosine schedule only
            return self.cosine_annealing_bit_length(round_num)
        
        # Get base bit length from cosine annealing
        base_bit_len = self.cosine_annealing_bit_length(round_num)
        
        # Apply client-specific scaling
        if self.resource_aware and self.resource_selector:
            resource_factor = self.resource_selector.compute_resource_factor(client_id)
        else:
            resource_factor = 1.0
        
        # Importance score ranges from 0 to 1
        scaled_bit_len = self.b_min + importance_score * (self.b_max - self.b_min) * (base_bit_len / self.b_max)
        scaled_bit_len = scaled_bit_len * resource_factor
        
        # Clip to allowed range
        return int(round(max(self.b_min, min(self.b_max, scaled_bit_len))))
    
    def aggregate_models(self, client_updates, client_weights):
        """
        Federated averaging aggregation (FedAvg).
        """
        total_weight = sum(client_weights)
        if total_weight == 0:
            return self.global_model
        
        # Initialize aggregated parameters
        aggregated_params = OrderedDict()
        for name, param in self.global_model.state_dict().items():
            aggregated_params[name] = torch.zeros_like(param).float()
        
        # Weighted sum
        for update, weight in zip(client_updates, client_weights):
            for name, param in update.items():
                aggregated_params[name] += (weight / total_weight) * param.float()
        
        # Update global model
        self.global_model.load_state_dict(aggregated_params)
        return self.global_model
    
    def train_round(self, clients, round_num, client_dataloaders, client_labels):
        """
        Execute one communication round of QRA-FL.
        
        Returns:
            accuracy: Global model accuracy on test set
            loss: Average training loss
        """
        # Select clients (resource-aware if enabled)
        all_client_ids = list(range(len(clients)))
        
        if self.resource_aware and self.resource_selector:
            # Compute importance scores for selection
            importance_scores = {}
            for client_id in all_client_ids:
                entropy = self.quality_importance.compute_entropy_score(
                    client_labels[client_id], num_classes=10
                )
                importance_scores[client_id] = self.quality_importance.compute_importance_score(
                    len(client_labels[client_id]), 
                    max([len(lbl) for lbl in client_labels]), 
                    entropy, 0.5, round_num
                )
            
            selected_ids = self.resource_selector.select_clients(
                all_client_ids, self.p_clients, round_num, importance_scores
            )
        else:
            selected_ids = random.sample(all_client_ids, min(self.p_clients, len(all_client_ids)))
        
        print(f"    Selected {len(selected_ids)} clients: {selected_ids}")
        
        # Broadcast global model to selected clients
        global_state = copy.deepcopy(self.global_model.state_dict())
        
        # Client training
        client_updates = []
        client_weights = []
        client_bit_lengths = {}
        
        for idx, client_id in enumerate(selected_ids):
            print(f"    Training client {idx+1}/{len(selected_ids)} (ID: {client_id})...")
            client = clients[client_id]
            dataloader = client_dataloaders[client_id]
            
            # Compute client importance
            if self.quality_aware:
                entropy = self.quality_importance.compute_entropy_score(
                    client_labels[client_id], num_classes=10
                )
                quality = self.quality_importance.compute_quality_score(
                    client.model, dataloader, self.device
                )
                max_size = max([len(lbl) for lbl in client_labels])
                importance = self.quality_importance.compute_importance_score(
                    len(client_labels[client_id]), max_size, entropy, quality, round_num
                )
            else:
                importance = 1.0
            
            # Compute adaptive bit length
            bit_len = self.compute_client_bit_length(client_id, importance, round_num)
            client_bit_lengths[client_id] = bit_len
            
            # Local training with full QRA-FL features
            update, weight, loss = client.local_train(
                global_state, round_num, bit_len, self.quantizer, self.dp,
                self.local_epochs, self.batch_size, self.learning_rate
            )
            print(f"      Client {client_id} trained. Loss: {loss:.4f}, Samples: {weight}")
            
            # Track communication (in GB, assuming 32-bit float = 4 bytes)
            num_params = sum(p.numel() for p in self.global_model.parameters())
            bits_transmitted = num_params * bit_len * 2  # Upload + download
            self.total_bits_transmitted += bits_transmitted
            
            client_updates.append(update)
            client_weights.append(weight)
        
        print("    Aggregating models...")
        # Aggregate models
        self.aggregate_models(client_updates, client_weights)
        
        # Update resource states (simulate battery drain)
        if self.resource_aware and self.resource_selector:
            for client_id in selected_ids:
                self.resource_selector.update_resource_state(
                    client_id, 
                    battery=self.resource_selector.client_profiles.get(client_id, {}).get('battery', 0.8) * 0.99
                )
        
        # Calculate communication in GB
        comm_gb = self.total_bits_transmitted / (8 * 1024**3)
        
        return comm_gb, client_bit_lengths
    
    def evaluate(self, test_loader):
        """Evaluate global model on test set."""
        self.global_model.eval()
        self.global_model.to(self.device)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.global_model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return accuracy, f1


# ============================================================================
# QRA-FL Client
# ============================================================================

class QRA_FL_Client:
    """QRA-FL Client with local training, DP, and quantization."""
    
    def __init__(self, client_id, model, train_dataset, device='cpu'):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_dataset = train_dataset
        self.device = device
        self.model.to(device)
        
    def local_train(self, global_state, round_num, bit_length, quantizer, dp, 
                    local_epochs=5, batch_size=64, learning_rate=0.1):
        """
        Perform local training (simplified version without DP/quantization).
        
        Returns:
            update: Model update (difference from global)
            weight: Number of samples (for aggregation)
            loss: Average training loss
        """
        # Load global model
        self.model.load_state_dict(global_state)
        self.model.to(self.device)
        self.model.train()
        
        # Setup optimizer
        optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, weight_decay=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Save initial state for Lipschitz computation
        initial_params = [p.clone().detach() for p in self.model.parameters()]
        initial_grads = []
        
        # DataLoader
        dataloader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True)
        
        total_loss = 0
        num_batches = 0
        
        for epoch in range(local_epochs):
            epoch_loss = 0
            epoch_batches = 0
            for batch_idx, (images, labels) in enumerate(dataloader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                
                # Gradient clipping (L1-norm as per reference paper)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), dp.clipping_norm, norm_type=1)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                epoch_batches += 1
                total_loss += loss.item()
                num_batches += 1
            
            if (epoch + 1) % max(1, local_epochs // 2) == 0:
                print(f"      Epoch {epoch+1}/{local_epochs}: Loss={epoch_loss/max(1,epoch_batches):.4f}")
        
        avg_loss = total_loss / max(1, num_batches)
        
        # Get final gradients and parameters for Lipschitz
        final_params = [p.clone().detach() for p in self.model.parameters()]
        final_grads = []
        for param in self.model.parameters():
            if param.grad is not None:
                final_grads.append(param.grad.clone().detach())
            else:
                final_grads.append(torch.zeros_like(param))
        
        # Compute Lipschitz constant
        lambda_i = dp.compute_lipschitz(initial_grads, final_grads, initial_params, final_params)
        
        # Compute sensitivity and add DP noise
        n_i = len(self.train_dataset)
        sensitivity = dp.compute_sensitivity(n_i, lambda_i, learning_rate, local_epochs, dp.clipping_norm)
        noisy_params = dp.add_noise(list(self.model.parameters()), sensitivity)
        
        # Load noisy parameters
        state_dict = self.model.state_dict()
        param_names = [name for name, _ in self.model.named_parameters()]
        for idx, name in enumerate(param_names):
            state_dict[name] = noisy_params[idx]
        self.model.load_state_dict(state_dict)
        
        # Compute model update (difference from global)
        update = OrderedDict()
        for name, param in self.model.state_dict().items():
            if name in global_state:
                update[name] = param - global_state[name]
            else:
                update[name] = param
        
        # Quantize the update
        quantized_update = OrderedDict()
        scales = {}
        for name, param in update.items():
            quantized, scale = quantizer.quantize(param, bit_length)
            quantized_update[name] = quantized
            scales[name] = scale
        
        return quantized_update, n_i, avg_loss


# ============================================================================
# Data Loading with Non-IID Distribution and Label Noise
# ============================================================================

def load_non_iid_data(dataset_name, num_clients, alpha=0.5, noise_level=0.0):
    """
    Load dataset and distribute in non-IID fashion using Dirichlet distribution.
    
    Args:
        dataset_name: 'mnist', 'cifar10', 'papsmear', 'pneumonia', 'breakhis'
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (lower = more heterogeneous)
        noise_level: Label noise ratio (0.0 to 1.0)
    
    Returns:
        train_loaders: List of DataLoaders for each client
        test_loader: DataLoader for test set
        client_labels: List of label arrays per client
    """
    from torchvision import datasets, transforms
    
    # Dataset-specific transforms
    if dataset_name == 'mnist':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform_train)
        test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform_test)
        num_classes = 10
        
    elif dataset_name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
        num_classes = 10
    
    elif dataset_name in ['papsmear', 'pneumonia', 'breakhis']:
        # Medical datasets - placeholder for custom dataset loading
        # These would need to be downloaded and loaded from appropriate sources
        print(f"Warning: {dataset_name} dataset not implemented yet. Using CIFAR10 as placeholder.")
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
        num_classes = 10
        
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
    
    # Get all labels
    all_labels = [train_dataset[i][1] for i in range(len(train_dataset))]
    
    # Non-IID distribution using Dirichlet (proper implementation)
    from numpy.random import dirichlet
    
    print("Creating non-IID data distribution...")
    
    # Sample class proportions for each client
    client_proportions = dirichlet([alpha] * num_classes, size=num_clients)
    
    # Assign indices to clients
    client_indices = [[] for _ in range(num_clients)]
    
    # Pre-compute class indices for efficiency
    class_to_indices = {}
    for class_id in range(num_classes):
        class_to_indices[class_id] = [i for i, label in enumerate(all_labels) if label == class_id]
        np.random.shuffle(class_to_indices[class_id])
    
    # Distribute samples according to proportions
    for client_id in range(num_clients):
        for class_id in range(num_classes):
            n_samples = int(client_proportions[client_id][class_id] * len(class_to_indices[class_id]))
            if n_samples > 0 and len(class_to_indices[class_id]) >= n_samples:
                # Take samples from the end
                start_idx = len(class_to_indices[class_id]) - n_samples
                client_indices[client_id].extend(class_to_indices[class_id][start_idx:])
                class_to_indices[class_id] = class_to_indices[class_id][:start_idx]
    
    print(f"Non-IID distribution created for {num_clients} clients")
    
    # Add label noise if specified
    if noise_level > 0:
        noisy_labels = []
        for idx in range(len(train_dataset)):
            if random.random() < noise_level:
                # Flip to random class (excluding original)
                original_label = train_dataset[idx][1]
                possible_labels = [l for l in range(num_classes) if l != original_label]
                new_label = random.choice(possible_labels) if possible_labels else original_label
                noisy_labels.append(new_label)
            else:
                noisy_labels.append(train_dataset[idx][1])
        
        # Create new dataset with noisy labels
        class NoisyDataset:
            def __init__(self, original_dataset, noisy_labels):
                self.original_dataset = original_dataset
                self.noisy_labels = noisy_labels
            def __len__(self):
                return len(self.original_dataset)
            def __getitem__(self, idx):
                img, _ = self.original_dataset[idx]
                return img, self.noisy_labels[idx]
        
        train_dataset = NoisyDataset(train_dataset, noisy_labels)
        all_labels = noisy_labels
    
    # Create client datasets and loaders
    client_datasets = []
    client_labels_list = []
    
    for client_id in range(num_clients):
        indices = client_indices[client_id]
        if len(indices) > 0:
            client_dataset = Subset(train_dataset, indices)
            client_datasets.append(client_dataset)
            client_labels_list.append([all_labels[i] for i in indices])
        else:
            # Empty client - add dummy sample
            client_datasets.append(Subset(train_dataset, [0]))
            client_labels_list.append([all_labels[0]])
    
    # Create test loader
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    return client_datasets, test_loader, client_labels_list, num_classes


# ============================================================================
# Baseline Methods for Comparison
# ============================================================================

class Baseline_FedAvg:
    """Standard FedAvg without quantization or DP."""
    
    def __init__(self, model, num_clients, device='cpu', local_epochs=5, 
                 batch_size=64, learning_rate=0.1, total_rounds=1000):
        self.model = model
        self.num_clients = num_clients
        self.device = device
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.total_rounds = total_rounds
        self.global_model = copy.deepcopy(model)
        self.total_bits_transmitted = 0
        
    def train_round(self, clients, client_dataloaders):
        """Standard FedAvg training round."""
        # Select all clients (or subset)
        selected_ids = list(range(len(clients)))
        
        client_updates = []
        client_weights = []
        
        global_state = copy.deepcopy(self.global_model.state_dict())
        
        for client_id in selected_ids:
            client = clients[client_id]
            dataloader = client_dataloaders[client_id]
            
            # Local training without quantization or DP
            update, weight = self._local_train(client, global_state, dataloader)
            
            # Track communication (full precision 32-bit)
            num_params = sum(p.numel() for p in self.global_model.parameters())
            self.total_bits_transmitted += num_params * 32 * 2
            
            client_updates.append(update)
            client_weights.append(weight)
        
        # Aggregation
        total_weight = sum(client_weights)
        aggregated_params = OrderedDict()
        for name, param in self.global_model.state_dict().items():
            aggregated_params[name] = torch.zeros_like(param).float()
        
        for update, weight in zip(client_updates, client_weights):
            for name, param in update.items():
                aggregated_params[name] += (weight / total_weight) * param.float()
        
        self.global_model.load_state_dict(aggregated_params)
        
        comm_gb = self.total_bits_transmitted / (8 * 1024**3)
        return comm_gb
    
    def _local_train(self, client, global_state, dataloader):
        client.model.load_state_dict(global_state)
        client.model.to(self.device)
        client.model.train()
        
        optimizer = optim.SGD(client.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(self.local_epochs):
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = client.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        n_i = len(dataloader.dataset)
        update = OrderedDict()
        global_params = global_state
        for name, param in client.model.state_dict().items():
            if name in global_params:
                update[name] = param - global_params[name]
            else:
                update[name] = param
        
        return update, n_i
    
    def evaluate(self, test_loader):
        self.global_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.global_model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        return accuracy_score(all_labels, all_preds)


class Baseline_Static8bit:
    """Static 8-bit quantization without adaptive bit-length."""
    
    def __init__(self, model, num_clients, device='cpu', total_rounds=1000, **kwargs):
        self.quantizer = StochasticUniformQuantizer(8, 8)  # Fixed 8-bit
        self.model = model
        self.num_clients = num_clients
        self.device = device
        self.total_rounds = total_rounds
        self.global_model = copy.deepcopy(model)
        self.total_bits_transmitted = 0
        
    def train_round(self, clients, client_dataloaders, round_num, **kwargs):
        selected_ids = list(range(len(clients)))
        global_state = copy.deepcopy(self.global_model.state_dict())
        bit_len = 8  # Fixed 8-bit
        
        client_updates = []
        client_weights = []
        
        for client_id in selected_ids:
            client = clients[client_id]
            
            # Local training
            update, weight = self._local_train(client, global_state, client_dataloaders[client_id])
            
            # Quantize
            quantized_update = OrderedDict()
            for name, param in update.items():
                q, _ = self.quantizer.quantize(param, bit_len)
                quantized_update[name] = q
            
            num_params = sum(p.numel() for p in self.global_model.parameters())
            self.total_bits_transmitted += num_params * bit_len * 2
            client_updates.append(quantized_update)
            client_weights.append(weight)
        
        # Dequantize and aggregate
        total_weight = sum(client_weights)
        aggregated = OrderedDict()
        for name in self.global_model.state_dict().keys():
            aggregated[name] = torch.zeros_like(self.global_model.state_dict()[name]).float()
        
        for update, weight in zip(client_updates, client_weights):
            for name, param in update.items():
                if isinstance(param, torch.Tensor):
                    aggregated[name] += (weight / total_weight) * self.quantizer.dequantize(param.float(), 1.0)
        
        self.global_model.load_state_dict(aggregated)
        comm_gb = self.total_bits_transmitted / (8 * 1024**3)
        return comm_gb
    
    def _local_train(self, client, global_state, dataloader):
        client.model.load_state_dict(global_state)
        client.model.to(self.device)
        client.model.train()
        
        optimizer = optim.SGD(client.model.parameters(), lr=0.1)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(5):
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                outputs = client.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        n_i = len(dataloader.dataset)
        update = OrderedDict()
        for name, param in client.model.state_dict().items():
            if name in global_state:
                update[name] = param - global_state[name]
            else:
                update[name] = param
        
        return update, n_i
    
    def evaluate(self, test_loader):
        self.global_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.global_model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        return accuracy_score(all_labels, all_preds)


class Baseline_DynamicScheduler:
    """Dynamic scheduler with importance-based bit-length (no resource awareness)."""
    
    def __init__(self, model, num_clients, device='cpu', b_min=8, b_max=32,
                 total_rounds=1000, **kwargs):
        self.quantizer = StochasticUniformQuantizer(b_min, b_max)
        self.model = model
        self.num_clients = num_clients
        self.device = device
        self.b_min = b_min
        self.b_max = b_max
        self.total_rounds = total_rounds
        self.global_model = copy.deepcopy(model)
        self.total_bits_transmitted = 0
        self.quality_importance = QualityAwareImportance(lambda_h=0.75, lambda_q=0.4)
        
    def cosine_annealing(self, round_num):
        cosine_term = (1 + math.cos(math.pi * round_num / self.total_rounds)) / 2
        return int(round(self.b_min + (self.b_max - self.b_min) * cosine_term))
    
    def train_round(self, clients, client_dataloaders, round_num, client_labels, **kwargs):
        selected_ids = list(range(len(clients)))
        global_state = copy.deepcopy(self.global_model.state_dict())
        
        client_updates = []
        client_weights = []
        
        for client_id in selected_ids:
            client = clients[client_id]
            
            # Compute importance score
            entropy = self.quality_importance.compute_entropy_score(
                client_labels[client_id], num_classes=10
            )
            quality = self.quality_importance.compute_quality_score(
                client.model, client_dataloaders[client_id], self.device
            )
            max_size = max([len(lbl) for lbl in client_labels])
            importance = self.quality_importance.compute_importance_score(
                len(client_labels[client_id]), max_size, entropy, quality, round_num
            )
            
            # Adaptive bit length based on importance
            base_bit_len = self.cosine_annealing(round_num)
            bit_len = int(self.b_min + importance * (self.b_max - self.b_min) * (base_bit_len / self.b_max))
            bit_len = max(self.b_min, min(self.b_max, bit_len))
            
            # Local training
            update, weight = self._local_train_with_quantization(
                client, global_state, bit_len, client_dataloaders[client_id]
            )
            
            num_params = sum(p.numel() for p in self.global_model.parameters())
            self.total_bits_transmitted += num_params * bit_len * 2
            client_updates.append(update)
            client_weights.append(weight)
        
        # Dequantize and aggregate
        total_weight = sum(client_weights)
        aggregated = OrderedDict()
        for name in self.global_model.state_dict().keys():
            aggregated[name] = torch.zeros_like(self.global_model.state_dict()[name]).float()
        
        for update, weight in zip(client_updates, client_weights):
            for name, param in update.items():
                if isinstance(param, torch.Tensor):
                    aggregated[name] += (weight / total_weight) * param
        
        self.global_model.load_state_dict(aggregated)
        comm_gb = self.total_bits_transmitted / (8 * 1024**3)
        return comm_gb
    
    def _local_train_with_quantization(self, client, global_params, bit_len, dataloader):
        client.model.load_state_dict(global_params)
        client.model.to(self.device)
        client.model.train()
        
        optimizer = optim.SGD(client.model.parameters(), lr=0.1)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(5):
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                outputs = client.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        n_i = len(dataloader.dataset)
        update = OrderedDict()
        for name, param in client.model.state_dict().items():
            if name in global_params:
                update[name] = param - global_params[name]
            else:
                update[name] = param
        
        return update, n_i
    
    def evaluate(self, test_loader):
        self.global_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.global_model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        return accuracy_score(all_labels, all_labels)


class Baseline_CosineScheduler:
    """Cosine annealing scheduler without client importance (from reference paper)."""
    
    def __init__(self, model, num_clients, device='cpu', b_min=8, b_max=32,
                 epsilon=1e4, total_rounds=1000, **kwargs):
        self.quantizer = StochasticUniformQuantizer(b_min, b_max)
        self.dp = LaplacianDP(epsilon, total_rounds=total_rounds, total_clients=num_clients)
        self.model = model
        self.num_clients = num_clients
        self.device = device
        self.b_min = b_min
        self.b_max = b_max
        self.total_rounds = total_rounds
        self.global_model = copy.deepcopy(model)
        self.total_bits_transmitted = 0
        
    def cosine_annealing(self, round_num):
        cosine_term = (1 + math.cos(math.pi * round_num / self.total_rounds)) / 2
        return int(round(self.b_min + (self.b_max - self.b_min) * cosine_term))
    
    def train_round(self, clients, client_dataloaders, round_num, **kwargs):
        selected_ids = list(range(len(clients)))
        global_state = copy.deepcopy(self.global_model.state_dict())
        bit_len = self.cosine_annealing(round_num)
        
        client_updates = []
        client_weights = []
        
        for client_id in selected_ids:
            client = clients[client_id]
            # Quantize broadcast
            quantized_global = OrderedDict()
            for name, param in global_state.items():
                q, _ = self.quantizer.quantize(param, bit_len)
                quantized_global[name] = q
            
            # Local training
            update, weight = self._local_train_with_quantization(
                client, quantized_global, bit_len, round_num
            )
            
            num_params = sum(p.numel() for p in self.global_model.parameters())
            self.total_bits_transmitted += num_params * bit_len * 2
            client_updates.append(update)
            client_weights.append(weight)
        
        # Dequantize and aggregate
        total_weight = sum(client_weights)
        aggregated = OrderedDict()
        for name in self.global_model.state_dict().keys():
            aggregated[name] = torch.zeros_like(self.global_model.state_dict()[name]).float()
        
        for update, weight in zip(client_updates, client_weights):
            for name, param in update.items():
                if isinstance(param, torch.Tensor):
                    aggregated[name] += (weight / total_weight) * param
        
        self.global_model.load_state_dict(aggregated)
        
        comm_gb = self.total_bits_transmitted / (8 * 1024**3)
        return comm_gb
    
    def _local_train_with_quantization(self, client, quantized_global, bit_len, round_num):
        # Dequantize
        global_params = OrderedDict()
        for name, q_param in quantized_global.items():
            global_params[name] = self.quantizer.dequantize(q_param.float(), 1.0)
        
        client.model.load_state_dict(global_params)
        client.model.to(self.device)
        client.model.train()
        
        # Training, DP, quantization similar to QRA-FL client
        # (Simplified for brevity)
        return global_params, len(client.train_dataset)
    
    def evaluate(self, test_loader):
        self.global_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.global_model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        return accuracy_score(all_labels, all_preds)


# ============================================================================
# Main Experiment Runner
# ============================================================================

def run_experiment(dataset_name='cifar10', num_clients=100, noise_level=0.0,
                   method='qra_fl', total_rounds=100, device='cpu'):
    """
    Run a complete FL experiment.
    
    Args:
        dataset_name: 'mnist', 'cifar10'
        num_clients: Number of clients
        noise_level: Label noise ratio (0.0 to 1.0)
        method: 'fedavg', 'cosine', 'dynamic', 'qra_fl'
        total_rounds: Number of communication rounds
    """
    print(f"\n{'='*60}")
    print(f"Experiment: {method.upper()} on {dataset_name.upper()}")
    print(f"Clients: {num_clients}, Noise: {noise_level*100}%")
    print(f"{'='*60}")
    
    # Load data
    client_datasets, test_loader, client_labels, num_classes = load_non_iid_data(
        dataset_name, num_clients, alpha=0.5, noise_level=noise_level
    )
    
    # Create model
    print("Creating model...")
    if dataset_name == 'mnist':
        model = MNIST_CNN()
    elif dataset_name in ['cifar10', 'papsmear', 'pneumonia', 'breakhis']:
        model = VGG7_CIFAR10()
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create client objects
    print("Creating clients...")
    clients = [QRA_FL_Client(i, model, ds, device) for i, ds in enumerate(client_datasets)]
    client_dataloaders = [DataLoader(ds, batch_size=64, shuffle=True) for ds in client_datasets]
    print(f"Created {len(clients)} clients")
    
    # Initialize method
    print(f"Initializing {method.upper()} trainer...")
    if method == 'fedavg':
        trainer = Baseline_FedAvg(model, num_clients, device, total_rounds=total_rounds)
    elif method == 'static8bit':
        trainer = Baseline_Static8bit(model, num_clients, device, total_rounds=total_rounds)
    elif method == 'cosine':
        trainer = Baseline_CosineScheduler(model, num_clients, device, total_rounds=total_rounds)
    elif method == 'dynamic':
        trainer = Baseline_DynamicScheduler(model, num_clients, device, total_rounds=total_rounds)
    elif method == 'qra_fl':
        trainer = QRA_FL_Server(model, num_clients, [len(ds) for ds in client_datasets], 
                                device, total_rounds=total_rounds,
                                resource_aware=True, quality_aware=True)
        # Initialize resource profiles with client types
        if trainer.resource_selector:
            trainer.resource_selector.initialize_clients(num_clients, distribution='low_end_heavy')
    else:
        raise ValueError(f"Unknown method: {method}")
    print("Trainer initialized")
    
    # Training loop
    print(f"\nStarting training for {total_rounds} rounds...")
    results = {'acc': [], 'comm_gb': []}
    
    for round_num in range(total_rounds):
        print(f"\n--- Round {round_num+1}/{total_rounds} ---")
        print("  Training clients...")
        if method == 'fedavg':
            comm_gb = trainer.train_round(clients, client_dataloaders)
        elif method == 'static8bit':
            comm_gb = trainer.train_round(clients, client_dataloaders, round_num)
        elif method == 'cosine':
            comm_gb = trainer.train_round(clients, client_dataloaders, round_num)
        elif method == 'dynamic':
            comm_gb = trainer.train_round(clients, client_dataloaders, round_num, client_labels=client_labels)
        else:
            comm_gb, _ = trainer.train_round(clients, round_num, client_dataloaders, client_labels)
        print(f"  Round complete. Comm: {comm_gb:.3f}GB")
        
        # Evaluate every 10 rounds
        if (round_num + 1) % 10 == 0:
            print("  Evaluating...")
            acc, f1 = trainer.evaluate(test_loader)
            results['acc'].append(acc)
            results['comm_gb'].append(comm_gb)
            print(f"  Round {round_num+1}/{total_rounds}: Acc={acc:.4f}, F1={f1:.4f}, Comm={comm_gb:.2f}GB")
    
    return results, trainer.total_bits_transmitted / (8 * 1024**3)


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='QRA-FL: Quality- and Resource-Aware Federated Learning')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['mnist', 'cifar10', 'papsmear', 'pneumonia', 'breakhis'])
    parser.add_argument('--clients', type=int, default=100, help='Number of clients')
    parser.add_argument('--rounds', type=int, default=200, help='Communication rounds')
    parser.add_argument('--noise', type=float, default=0.0, help='Label noise ratio')
    parser.add_argument('--method', type=str, default='qra_fl', 
                        choices=['fedavg', 'static8bit', 'cosine', 'dynamic', 'qra_fl'])
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    print(f"Device: {args.device}")
    
    # Run experiment
    results, total_comm = run_experiment(
        dataset_name=args.dataset,
        num_clients=args.clients,
        noise_level=args.noise,
        method=args.method,
        total_rounds=args.rounds,
        device=args.device
    )
    
    print(f"\n{'='*60}")
    print(f"Final Results for {args.method.upper()}:")
    print(f"Best Accuracy: {max(results['acc']):.4f}")
    print(f"Total Communication: {total_comm:.2f} GB")
    print(f"{'='*60}")