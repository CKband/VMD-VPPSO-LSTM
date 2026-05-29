import numpy as np

def _apply_bounds_and_steps(position, lb, ub, steps=None):
    position = np.clip(position, lb, ub)
    if steps is None:
        return position
    for idx, step in enumerate(steps):
        if step is None:
            continue
        if step == 1:
            position[idx] = np.round(position[idx])
        else:
            position[idx] = np.round(position[idx] / step) * step
    return np.clip(position, lb, ub)

def VPPSO(NT, max_iteration, lb, ub, dim, fobj, steps=None):
    lb = np.array(lb) * np.ones(dim)
    ub = np.array(ub) * np.ones(dim)
    
    N = int(round(NT * 0.5))
    
    c1 = 1.5
    c2 = 1.2
    
    X_min = lb
    X_max = ub
    V_max = (ub - lb) * 0.25
    V_min = -V_max
    
    gbest_fitness = float('inf')
    gbest = np.zeros(dim)
    
    # Initialization
    Position = np.zeros((NT, dim))
    Velocity = np.zeros((N, dim))
    fitness = np.zeros(NT)
    Pbest = np.zeros((NT, dim))
    Pbest_fitness = np.full(NT, float('inf'))
    
    for i in range(N):
        Position[i] = X_min + (X_max - X_min) * np.random.rand(dim)
        Position[i] = _apply_bounds_and_steps(Position[i], lb, ub, steps)
        Velocity[i] = np.zeros(dim)
        fitness[i] = fobj(Position[i])
        Pbest[i] = Position[i]
        Pbest_fitness[i] = fitness[i]
        if Pbest_fitness[i] < gbest_fitness:
            gbest = Pbest[i].copy()
            gbest_fitness = Pbest_fitness[i]
    
    Fitness_Curve = np.zeros(max_iteration)
    
    for t in range(max_iteration):
        ww = np.exp(-(2.5 * (t+1) / max_iteration) ** 2.5)  # Equ.12
        
        # First swarm update
        for i in range(N):
            if np.random.rand() < 0.3:
                # Equ.13
                Velocity[i] = np.abs(Velocity[i]) ** (np.random.rand() * ww) + \
                             np.random.rand() * c1 * (Pbest[i] - Position[i]) + \
                             np.random.rand() * c2 * (gbest - Position[i])
            
            # Velocity clamping
            Velocity[i] = np.clip(Velocity[i], V_min, V_max)
            Position[i] += Velocity[i]
            
            # Boundary check
            Position[i] = _apply_bounds_and_steps(Position[i], lb, ub, steps)
        
        # Second swarm generation
        for i in range(N, NT):
            CC = ww * np.random.rand() * np.abs(gbest) ** ww  # Equ.15
            for j in range(dim):
                if np.random.rand() < 0.5:
                    Position[i, j] = gbest[j] + CC[j]
                else:
                    Position[i, j] = gbest[j] - CC[j]
            
            # Boundary check
            Position[i] = _apply_bounds_and_steps(Position[i], lb, ub, steps)
        
        # Evaluate fitness and update best positions
        for i in range(NT):
            fitness[i] = fobj(Position[i])
            
            if i < N:
                if fitness[i] < Pbest_fitness[i]:
                    Pbest[i] = Position[i].copy()
                    Pbest_fitness[i] = fitness[i]
                    
                    if Pbest_fitness[i] < gbest_fitness:
                        gbest = Pbest[i].copy()
                        gbest_fitness = Pbest_fitness[i]
            else:
                if fitness[i] < gbest_fitness:
                    gbest = Position[i].copy()
                    gbest_fitness = fitness[i]
        
        Fitness_Curve[t] = gbest_fitness
    
    return gbest_fitness, gbest, Fitness_Curve
