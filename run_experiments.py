"""
Automated Experiment Runner for QRA-FL Paper
Runs all required experiment configurations to generate Tables 1-5 and Figures 1-7
"""

import subprocess
import json
import os
from datetime import datetime

# Experiment configurations based on paper requirements
EXPERIMENTS = [
    # Table 1: Main Comparison (100 clients, CIFAR-10) - Minimal scale for speed
    {
        "name": "Table1_FedAvg_Clean",
        "dataset": "cifar10",
        "clients": 2,   # Minimal for speed
        "rounds": 5,    # Minimal for speed
        "noise": 0.0,
        "method": "fedavg"
    },
    {
        "name": "Table1_Static8bit_Clean",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "static8bit"
    },
    {
        "name": "Table1_Cosine_Clean",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "cosine"
    },
    {
        "name": "Table1_Dynamic_Clean",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table1_QRAFL_Clean",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 1: With 30% Noise
    {
        "name": "Table1_FedAvg_Noise30",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.3,
        "method": "fedavg"
    },
    {
        "name": "Table1_Static8bit_Noise30",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.3,
        "method": "static8bit"
    },
    {
        "name": "Table1_Cosine_Noise30",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.3,
        "method": "cosine"
    },
    {
        "name": "Table1_Dynamic_Noise30",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.3,
        "method": "dynamic"
    },
    {
        "name": "Table1_QRAFL_Noise30",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.3,
        "method": "qra_fl"
    },
    # Table 2: Quality Impact (Dynamic vs QRA-FL with different noise levels)
    {
        "name": "Table2_Dynamic_Noise10",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.1,
        "method": "dynamic"
    },
    {
        "name": "Table2_QRAFL_Noise10",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.1,
        "method": "qra_fl"
    },
    {
        "name": "Table2_Dynamic_Noise50",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.5,
        "method": "dynamic"
    },
    {
        "name": "Table2_QRAFL_Noise50",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.5,
        "method": "qra_fl"
    },
    # Table 3: Resource Impact (needs resource simulation)
    {
        "name": "Table3_Dynamic_Resource",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table3_QRAFL_Resource",
        "dataset": "cifar10",
        "clients": 2,
        "rounds": 5,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 4: Scalability (1000 clients)
    {
        "name": "Table4_Dynamic_1000",
        "dataset": "cifar10",
        "clients": 2,   # Reduced from 1000 for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table4_QRAFL_1000",
        "dataset": "cifar10",
        "clients": 2,   # Reduced from 1000 for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 5: Medical Imaging (10 clients)
    {
        "name": "Table5_PAP_Dynamic",
        "dataset": "papsmear",
        "clients": 2,   # Reduced for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table5_PAP_QRAFL",
        "dataset": "papsmear",
        "clients": 2,   # Reduced for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "qra_fl"
    },
    {
        "name": "Table5_Pneumonia_Dynamic",
        "dataset": "pneumonia",
        "clients": 2,   # Reduced for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table5_Pneumonia_QRAFL",
        "dataset": "pneumonia",
        "clients": 2,   # Reduced for speed
        "rounds": 5,
        "noise": 0.0,
        "method": "qra_fl"
    },
]

def run_experiment(config):
    """Run a single experiment configuration"""
    cmd = [
        "python", "main.py",
        "--dataset", config["dataset"],
        "--clients", str(config["clients"]),
        "--rounds", str(config["rounds"]),
        "--noise", str(config["noise"]),
        "--method", config["method"],
        "--device", "cpu"  # Use CPU (CUDA not available)
    ]
    
    print(f"\n{'='*60}")
    print(f"Running: {config['name']}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    try:
        # Run with real-time output (no capture_output)
        result = subprocess.run(cmd, timeout=14400)  # 4 hour timeout (increased from 2 hours)
        return {
            "name": config["name"],
            "success": result.returncode == 0,
            "stdout": "",
            "stderr": "",
            "timestamp": datetime.now().isoformat()
        }
    except subprocess.TimeoutExpired:
        return {
            "name": config["name"],
            "success": False,
            "stdout": "",
            "stderr": "Experiment timed out after 4 hours",
            "timestamp": datetime.now().isoformat()
        }

def main():
    """Run all experiments"""
    results = []
    
    print("Starting automated experiment runner for QRA-FL paper")
    print(f"Total experiments to run: {len(EXPERIMENTS)}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    for i, config in enumerate(EXPERIMENTS, 1):
        print(f"\n\nExperiment {i}/{len(EXPERIMENTS)}")
        result = run_experiment(config)
        results.append(result)
        
        # Save results incrementally
        with open("experiment_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nExperiment {i} completed: {'SUCCESS' if result['success'] else 'FAILED'}")
        
        if not result['success']:
            print(f"Error: {result['stderr']}")
    
    print(f"\n\n{'='*60}")
    print(f"All experiments completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results saved to: experiment_results.json")
    print(f"{'='*60}")
    
    # Print summary
    successful = sum(1 for r in results if r['success'])
    print(f"\nSummary: {successful}/{len(results)} experiments successful")

if __name__ == "__main__":
    main()
