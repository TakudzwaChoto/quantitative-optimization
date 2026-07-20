"""
Experiment Runner for QRA-FL Paper - Main Results
Runs experiments with 500 rounds as recommended for paper submission
"""

import subprocess
import json
from datetime import datetime

# Experiment configurations for paper submission (500 rounds)
EXPERIMENTS_PAPER = [
    # Table 1: Main Comparison (20 clients, CIFAR-10, 500 rounds for CPU)
    {
        "name": "Table1_FedAvg_Clean_Paper",
        "dataset": "cifar10",
        "clients": 20,  # Reduced for CPU
        "rounds": 500,  # As requested
        "noise": 0.0,
        "method": "fedavg"
    },
    {
        "name": "Table1_Static8bit_Clean_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "static8bit"
    },
    {
        "name": "Table1_Cosine_Clean_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "cosine"
    },
    {
        "name": "Table1_Dynamic_Clean_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table1_QRAFL_Clean_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 1: With 30% Noise
    {
        "name": "Table1_FedAvg_Noise30_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.3,
        "method": "fedavg"
    },
    {
        "name": "Table1_Static8bit_Noise30_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.3,
        "method": "static8bit"
    },
    {
        "name": "Table1_Cosine_Noise30_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.3,
        "method": "cosine"
    },
    {
        "name": "Table1_Dynamic_Noise30_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.3,
        "method": "dynamic"
    },
    {
        "name": "Table1_QRAFL_Noise30_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.3,
        "method": "qra_fl"
    },
    # Table 2: Quality Impact (Dynamic vs QRA-FL with different noise levels)
    {
        "name": "Table2_Dynamic_Noise10_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.1,
        "method": "dynamic"
    },
    {
        "name": "Table2_QRAFL_Noise10_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.1,
        "method": "qra_fl"
    },
    {
        "name": "Table2_Dynamic_Noise50_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.5,
        "method": "dynamic"
    },
    {
        "name": "Table2_QRAFL_Noise50_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.5,
        "method": "qra_fl"
    },
    # Table 3: Resource Impact
    {
        "name": "Table3_Dynamic_Resource_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table3_QRAFL_Resource_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 4: Scalability (1000 clients)
    {
        "name": "Table4_Dynamic_1000_Paper",
        "dataset": "cifar10",
        "clients": 20,  # Reduced from 1000 for CPU
        "rounds": 500,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table4_QRAFL_1000_Paper",
        "dataset": "cifar10",
        "clients": 20,
        "rounds": 500,
        "noise": 0.0,
        "method": "qra_fl"
    },
    # Table 5: Medical Imaging (10 clients)
    {
        "name": "Table5_PAP_Dynamic_Paper",
        "dataset": "papsmear",
        "clients": 10,
        "rounds": 500,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table5_PAP_QRAFL_Paper",
        "dataset": "papsmear",
        "clients": 10,
        "rounds": 500,
        "noise": 0.0,
        "method": "qra_fl"
    },
    {
        "name": "Table5_Pneumonia_Dynamic_Paper",
        "dataset": "pneumonia",
        "clients": 10,
        "rounds": 500,
        "noise": 0.0,
        "method": "dynamic"
    },
    {
        "name": "Table5_Pneumonia_QRAFL_Paper",
        "dataset": "pneumonia",
        "clients": 10,
        "rounds": 500,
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
        # Run with real-time output
        result = subprocess.run(cmd, timeout=28800)  # 8 hour timeout for 500 rounds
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
            "stderr": "Experiment timed out after 8 hours",
            "timestamp": datetime.now().isoformat()
        }

def main():
    """Run all paper experiments"""
    results = []
    
    print("Starting paper experiment runner for QRA-FL")
    print(f"Total experiments to run: {len(EXPERIMENTS_PAPER)}")
    print(f"Configuration: 20 clients, 500 rounds (CPU-optimized)")
    print(f"Note: Reduced from 100 clients due to CPU constraints.")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    for i, config in enumerate(EXPERIMENTS_PAPER, 1):
        print(f"\n\nExperiment {i}/{len(EXPERIMENTS_PAPER)}")
        result = run_experiment(config)
        results.append(result)
        
        # Save results incrementally
        with open("experiment_results_paper.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nExperiment {i} completed: {'SUCCESS' if result['success'] else 'FAILED'}")
        
        if not result['success']:
            print(f"Error: {result['stderr']}")
    
    print(f"\n\n{'='*60}")
    print(f"All paper experiments completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results saved to: experiment_results_paper.json")
    print(f"{'='*60}")
    
    # Print summary
    successful = sum(1 for r in results if r['success'])
    print(f"\nSummary: {successful}/{len(results)} experiments successful")

if __name__ == "__main__":
    main()
