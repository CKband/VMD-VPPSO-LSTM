import numpy as np
    
def apso(func, lb, ub, ieqcons=[], f_ieqcons=None, args=(), kwargs={}, 
        swarmsize=100, omega=(0.9, 0.4), phip=0.5, phig=0.5, maxiter=100, 
        minstep=1e-8, minfunc=1e-8, debug=True):
    """
    Perform an adaptive particle swarm optimization (APSO)
   
    Parameters
    ==========
    func : function
        The function to be minimized
    lb : array
        The lower bounds of the design variable(s)
    ub : array
        The upper bounds of the design variable(s)
   
    Optional
    ========
    ieqcons : list
        A list of functions of length n such that ieqcons[j](x,*args) >= 0.0 in 
        a successfully optimized problem (Default: [])
    f_ieqcons : function
        Returns a 1-D array in which each element must be greater or equal 
        to 0.0 in a successfully optimized problem. If f_ieqcons is specified, 
        ieqcons is ignored (Default: None)
    args : tuple
        Additional arguments passed to objective and constraint functions
        (Default: empty tuple)
    kwargs : dict
        Additional keyword arguments passed to objective and constraint 
        functions (Default: empty dict)
    swarmsize : int
        The number of particles in the swarm (Default: 100)
    omega : scalar or tuple
        Particle velocity scaling factor. If a tuple of two scalars is provided, 
        it will linearly decrease from the first value to the second during iterations.
        (Default: (0.9, 0.4))
    phip : scalar
        Scaling factor to search away from the particle's best known position
        (Default: 0.5)
    phig : scalar
        Scaling factor to search away from the swarm's best known position
        (Default: 0.5)
    maxiter : int
        The maximum number of iterations for the swarm to search (Default: 100)
    minstep : scalar
        The minimum stepsize of swarm's best position before the search
        terminates (Default: 1e-8)
    minfunc : scalar
        The minimum change of swarm's best objective value before the search
        terminates (Default: 1e-8)
    debug : boolean
        If True, progress statements will be displayed every iteration
        (Default: False)
   
    Returns
    =======
    g : array
        The swarm's best known position (optimal design)
    f : scalar
        The objective value at ``g``
    """
   
    assert len(lb) == len(ub), 'Lower- and upper-bounds must be the same length'
    assert hasattr(func, '__call__'), 'Invalid function handle'
    lb = np.array(lb)
    ub = np.array(ub)
    assert np.all(ub > lb), 'All upper-bound values must be greater than lower-bound values'

    # Handle omega parameter for adaptive PSO
    if isinstance(omega, (list, tuple)):
        if len(omega) != 2:
            raise ValueError("omega must be a scalar or a tuple of two elements (initial, final)")
        omega_initial, omega_final = omega
    else:
        omega_initial = omega
        omega_final = omega
   
    vhigh = np.abs(ub - lb)
    vlow = -vhigh
    
    # Check for constraint function(s)
    obj = lambda x: func(x, *args, **kwargs)
    if f_ieqcons is None:
        if not len(ieqcons):
            cons = lambda x: np.array([0])
        else:
            cons = lambda x: np.array([y(x, *args, **kwargs) for y in ieqcons])
    else:
        cons = lambda x: np.array(f_ieqcons(x, *args, **kwargs))
        
    def is_feasible(x):
        return np.all(cons(x) >= 0)
        
    # Initialize the particle swarm
    S = swarmsize
    D = len(lb)
    x = np.random.rand(S, D) * (ub - lb) + lb  # Initialize positions within bounds
    v = np.zeros_like(x)
    p = x.copy()
    fp = np.array([obj(p_i) for p_i in p])
    g = p[0].copy()
    fg = 1e100

    # Find initial feasible solution if possible
    for i in range(S):
        if fp[i] < fg and is_feasible(p[i]):
            fg = fp[i]
            g = p[i].copy()

    # APSO main loop
    it = 1
    while it <= maxiter:
        # Calculate adaptive omega for current iteration
        if maxiter > 1:
            current_omega = omega_initial - (omega_initial - omega_final) * ((it - 1) / (maxiter - 1))
        else:
            current_omega = omega_initial

        rp = np.random.uniform(size=(S, D))
        rg = np.random.uniform(size=(S, D))
        
        for i in range(S):
            # Update velocity with adaptive omega
            v[i] = current_omega * v[i] + phip * rp[i] * (p[i] - x[i]) + phig * rg[i] * (g - x[i])
            
            # Update position and apply bounds
            x[i] = np.clip(x[i] + v[i], lb, ub)
            fx = obj(x[i])
            
            # Update personal best if improved and feasible
            if fx < fp[i] and is_feasible(x[i]):
                p[i] = x[i].copy()
                fp[i] = fx

                # Update global best if improved
                if fx < fg:
                    fg = fx
                    g = x[i].copy()
                    if debug:
                        print(f'Iter {it}: New global best: {g}, f={fg}')
                    
                    # Check termination criteria
                    if np.abs(fg - fx) <= minfunc:
                        print(f'Stopping: Function change < {minfunc}')
                        return g, fg
                    if np.linalg.norm(g - x[i]) <= minstep:
                        print(f'Stopping: Position change < {minstep}')
                        return g, fg

        if debug:
            print(f'Iter {it}: Current best = {g}, f = {fg}')
        it += 1

    print(f'Stopping: Max iterations ({maxiter}) reached')
    return g, fg