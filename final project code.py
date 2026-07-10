import random
import matplotlib.pyplot as plt
import numpy as np

print("🚀 Starting MSBO Cloud Optimization with Memory...")

# Model parameters
NUM_HOSTS, NUM_VMS = 20, 30
HOST_CPU_CAPACITY = [100] * NUM_HOSTS
HOST_MEM_CAPACITY = [256] * NUM_HOSTS
P_IDLE, P_MAX = 100, 250
POP_SIZE, ITERATIONS = 30, 100

random.seed(42)  # Reproducible
VM_CPU_DEMAND = [random.randint(5, 20) for _ in range(NUM_VMS)]
VM_MEM_DEMAND = [random.randint(4, 32) for _ in range(NUM_VMS)]
print(f"Generated {NUM_VMS} VMs | Avg CPU: {sum(VM_CPU_DEMAND)/NUM_VMS:.1f}, Avg Mem: {sum(VM_MEM_DEMAND)/NUM_VMS:.1f}GB")

def calculate_energy(solution):
    host_cpu_load = [0] * NUM_HOSTS
    host_mem_load = [0] * NUM_HOSTS
    for vm, host in enumerate(solution):
        host_cpu_load[host] += VM_CPU_DEMAND[vm]
        host_mem_load[host] += VM_MEM_DEMAND[vm]
    
    total_energy, penalty = 0, 0
    for i in range(NUM_HOSTS):
        cpu_util = host_cpu_load[i] / HOST_CPU_CAPACITY[i]
        mem_util = host_mem_load[i] / HOST_MEM_CAPACITY[i]
        if cpu_util > 1 or mem_util > 1:
            penalty += 1000
            cpu_util = min(cpu_util, 1)
        if host_cpu_load[i] > 0:
            power = P_IDLE + (P_MAX - P_IDLE) * cpu_util
            total_energy += power
    return total_energy + penalty

def calculate_utilizations(solution):
    host_cpu_load = [0] * NUM_HOSTS
    host_mem_load = [0] * NUM_HOSTS
    for vm, host in enumerate(solution):
        host_cpu_load[host] += VM_CPU_DEMAND[vm]
        host_mem_load[host] += VM_MEM_DEMAND[vm]
    host_cpu_util = [min(l/HOST_CPU_CAPACITY[i], 1) for i, l in enumerate(host_cpu_load)]
    host_mem_util = [min(l/HOST_MEM_CAPACITY[i], 1) for i, l in enumerate(host_mem_load)]
    return host_cpu_util, host_mem_util, sum(host_cpu_util)/NUM_HOSTS, sum(host_mem_util)/NUM_HOSTS

# MSBO algorithm
def initialize_population(): return [[random.randint(0, NUM_HOSTS-1) for _ in range(NUM_VMS)] for _ in range(POP_SIZE)]
def move_towards_blackhole(star, blackhole): return [blackhole[i] if random.random() < 0.7 else star[i] for i in range(NUM_VMS)]
def modified_mutation(star): star = star[:]; star[random.randint(0, NUM_VMS-1)] = random.randint(0, NUM_HOSTS-1); return star

# Main execution
population = initialize_population()
best_solution, best_energy = None, float('inf')
energy_history = []

for iteration in range(ITERATIONS):
    fitness = [calculate_energy(sol) for sol in population]
    min_idx = fitness.index(min(fitness))
    blackhole = population[min_idx]
    
    if fitness[min_idx] < best_energy:
        best_energy, best_solution = fitness[min_idx], blackhole[:]
    energy_history.append(best_energy)
    
    population[min_idx]  # Keep blackhole
    population = [blackhole if i == min_idx else modified_mutation(move_towards_blackhole(sol, blackhole)) 
                  if random.random() < 0.2 else move_towards_blackhole(sol, blackhole) 
                  for i, sol in enumerate(population)]
    
    if iteration % 20 == 0: print(f"Iter {iteration}: Energy = {best_energy:.1f}")

# Visualizations (2x2 dashboard)
host_cpu_util, host_mem_util, avg_cpu, avg_mem = calculate_utilizations(best_solution)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Energy convergence
axes[0,0].plot(energy_history, 'b-', linewidth=2, marker='o')
axes[0,0].set_title('Energy Convergence')
axes[0,0].grid(True, alpha=0.3)

# CPU utilization
hosts = range(1, NUM_HOSTS+1)
axes[0,1].bar(hosts, [u*100 for u in host_cpu_util], color='skyblue', alpha=0.8)
axes[0,1].set_title(f'CPU Utilization\nAvg: {avg_cpu*100:.1f}%')
axes[0,1].grid(True, alpha=0.3, axis='y')

# Memory utilization
axes[1,0].bar(hosts, [u*100 for u in host_mem_util], color='lightcoral', alpha=0.8)
axes[1,0].set_title(f'Memory Utilization\nAvg: {avg_mem*100:.1f}%')
axes[1,0].grid(True, alpha=0.3, axis='y')

# Combined
width = 0.35
axes[1,1].bar([h-width/2 for h in hosts], [u*100 for u in host_cpu_util], width, label='CPU', alpha=0.8)
axes[1,1].bar([h+width/2 for h in hosts], [u*100 for u in host_mem_util], width, label='Memory', alpha=0.8)
axes[1,1].set_title('Combined Utilization')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('msbo_cloud_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n🎉 COMPLETE! Best Energy: {best_energy:.1f}")
print(f"Avg CPU: {avg_cpu*100:.1f}% | Avg Mem: {avg_mem*100:.1f}%")
print("Dashboard saved: msbo_cloud_dashboard.png")
