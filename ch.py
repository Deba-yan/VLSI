import numpy as np
import matplotlib.pyplot as plt
import random
import math
import csv
import os

def run_optimizer():
    print("=" * 60)
    print("      VLSI COMPONENT PLACEMENT OPTIMIZER (SIMULATED ANNEALING)")
    print("=" * 60)
    
    # Chip dimensions can be customized; component and connection data come from CSV files.
    choice = input("Do you want to enter custom chip dimensions? (y/n): ").strip().lower()
    if choice == 'y':
        try:
            chip_width = float(input("Enter chip width (e.g., 100): "))
            chip_height = float(input("Enter chip height (e.g., 100): "))
        except ValueError:
            print("Invalid input! Falling back to 100x100 chip.")
            chip_width, chip_height = 100.0, 100.0
    else:
        chip_width, chip_height = 100.0, 100.0
        print(f"Using default chip dimensions: {chip_width}x{chip_height}.")

    # Load component dimensions from dataset/components.csv
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    with open(os.path.join(data_dir, "components.csv"), newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        components = [
            {"id": row["component_id"], "w": int(row["width"]), "h": int(row["height"])}
            for row in reader
        ]

    # Load connections from dataset/nets.csv and convert IDs to component indexes
    component_index = {component["id"]: i for i, component in enumerate(components)}
    nets = []
    with open(os.path.join(data_dir, "nets.csv"), newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            source_id = row["source"]
            destination_id = row["destination"]
            if source_id in component_index and destination_id in component_index:
                u, v = component_index[source_id], component_index[destination_id]
                if u != v and (u, v) not in nets and (v, u) not in nets:
                    nets.append((u, v))

    num_components = len(components)
    print(f"Loaded {num_components} components and {len(nets)} connections from the dataset.")

    def compute_cost(pos):
        total_hpwl = 0
        for u, v in nets:
            cx_u = pos[u][0] + components[u]["w"] / 2
            cy_u = pos[u][1] + components[u]["h"] / 2
            cx_v = pos[v][0] + components[v]["w"] / 2
            cy_v = pos[v][1] + components[v]["h"] / 2
            total_hpwl += abs(cx_u - cx_v) + abs(cy_u - cy_v)
            
        total_overlap = 0
        for i in range(num_components):
            for j in range(i + 1, num_components):
                inter_x = max(0, min(pos[i][0] + components[i]["w"], pos[j][0] + components[j]["w"]) - max(pos[i][0], pos[j][0]))
                inter_y = max(0, min(pos[i][1] + components[i]["h"], pos[j][1] + components[j]["h"]) - max(pos[i][1], pos[j][1]))
                total_overlap += inter_x * inter_y
                
        # Boundary penalty check
        oob_penalty = 0
        for i in range(num_components):
            x, y = pos[i]
            w, h = components[i]["w"], components[i]["h"]
            if x < 0: oob_penalty += abs(x)
            if y < 0: oob_penalty += abs(y)
            if x + w > chip_width: oob_penalty += (x + w - chip_width)
            if y + h > chip_height: oob_penalty += (y + h - chip_height)
                
        cost = total_hpwl + (15.0 * total_overlap) + (25.0 * oob_penalty)
        return cost, total_hpwl, total_overlap

    # Initial random placement
    initial_pos = [
        (random.uniform(0, chip_width - c["w"]), random.uniform(0, chip_height - c["h"]))
        for c in components
    ]
    
    current_pos = list(initial_pos)
    init_cost, init_hpwl, init_overlap = compute_cost(current_pos)
    current_cost = init_cost
    best_pos = list(current_pos)
    best_cost = current_cost

    # Simulated Annealing Parameters
    T = 1000.0
    T_min = 0.05
    alpha = 0.95
    max_iter = 150
    
    cost_history = [current_cost]

    print("\n[INFO] Running Simulated Annealing optimization...")
    while T > T_min:
        for _ in range(max_iter):
            new_pos = list(current_pos)
            idx = random.randint(0, num_components - 1)
            
            dx = random.uniform(-15, 15) * (T / 1000.0 + 0.1)
            dy = random.uniform(-15, 15) * (T / 1000.0 + 0.1)
            
            nx = max(0, min(chip_width - components[idx]["w"], new_pos[idx][0] + dx))
            ny = max(0, min(chip_height - components[idx]["h"], new_pos[idx][1] + dy))
            new_pos[idx] = (nx, ny)
            
            new_cost, _, _ = compute_cost(new_pos)
            delta = new_cost - current_cost
            
            if delta < 0 or random.random() < math.exp(-delta / T):
                current_pos = new_pos
                current_cost = new_cost
                if current_cost < best_cost:
                    best_pos = list(current_pos)
                    best_cost = current_cost
                    
        cost_history.append(current_cost)
        T *= alpha

    final_cost, final_hpwl, final_overlap = compute_cost(best_pos)

    print("\n--- OPTIMIZATION RESULTS ---")
    print(f"Initial HPWL: {init_hpwl:.2f} | Initial Overlap: {init_overlap:.2f}")
    print(f"Final HPWL:   {final_hpwl:.2f} | Final Overlap:   {final_overlap:.2f}")
    print(f"Cost Reduction: {((init_cost - final_cost) / init_cost) * 100:.1f}%\n")

    # Plotting results
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    def draw_layout(ax, pos, title):
        ax.set_xlim(0, chip_width)
        ax.set_ylim(0, chip_height)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('X Coordinate (µm)')
        ax.set_ylabel('Y Coordinate (µm)')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        for u, v in nets:
            cx_u, cy_u = pos[u][0] + components[u]["w"]/2, pos[u][1] + components[u]["h"]/2
            cx_v, cy_v = pos[v][0] + components[v]["w"]/2, pos[v][1] + components[v]["h"]/2
            ax.plot([cx_u, cx_v], [cy_u, cy_v], 'k--', alpha=0.4, linewidth=1)
            
        colors = plt.cm.tab20(np.linspace(0, 1, num_components))
        for i in range(num_components):
            x, y = pos[i]
            w, h = components[i]["w"], components[i]["h"]
            rect = plt.Rectangle((x, y), w, h, facecolor=colors[i], edgecolor='black', alpha=0.7, linewidth=1.5)
            ax.add_patch(rect)
            ax.text(x + w/2, y + h/2, components[i]["id"], ha='center', va='center', fontsize=9, fontweight='bold', color='white')

    draw_layout(axes[0], initial_pos, f"Initial Placement\n(HPWL: {init_hpwl:.1f}, Overlap: {init_overlap:.1f})")
    draw_layout(axes[1], best_pos, f"Optimized Placement (SA)\n(HPWL: {final_hpwl:.1f}, Overlap: {final_overlap:.1f})")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_optimizer()