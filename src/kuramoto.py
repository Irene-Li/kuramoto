
import numpy as np
from scipy.integrate import ode 
from numpy.random import MT19937
from numpy.random import RandomState, SeedSequence
from tqdm import tqdm

class Kuramoto():
    
    def __init__(self, epsilon, gamma, sigma, mean_omega, BC="PBC", grad=None):
        # Initialises the class with the model parameters 
        self.epsilon = epsilon 
        self.gamma = gamma 
        self.sigma = sigma
        self.mean_omega = mean_omega 
        self.BC = BC
        self._coupling = self._coupling1
        if BC == 'grad': 
            self.grad = grad 
        
    def initialise(self, L, T, n_frames, init=None, seed=None): 
        # Set up the simulation parameters 
        self.L = int(L) 
        self.size = int(L)
        self.T = T 
        self.n_frames = int(n_frames)
        self.step_size = T/float(n_frames)
        if seed is None:
            self.omegas = self.sigma*np.random.normal(size=(L)) + self.mean_omega
        else: 
            rs = RandomState(MT19937(SeedSequence(seed)))
            self.omegas = self.sigma*rs.normal(size=(L)) + self.mean_omega 
        if init is not None: 
            self.initial_state = init 
        else: 
            self.initial_state = np.zeros((self.L))

    def evolve(self):
        # The core function that integrates the ODEs forward. 
        
        self.res = np.zeros((self.n_frames, self.size))
        theta = np.copy(self.initial_state) 
        n = 0 

        f = lambda t, x: self._det_rhs(x)
        r = ode(f).set_integrator('lsoda', rtol=1e-6, first_step=1e-4)
        r.set_initial_value(theta, 0)

        for i in tqdm(range(self.n_frames)):
            if r.successful():
                self.res[i] = theta
                theta = r.integrate(r.t+self.step_size)
                theta = theta % (2*np.pi)
        
    def _coupling1(self, theta): 
        return np.sin(theta) + self.gamma*(1-np.cos(theta))

    def _coupling2(self, theta): 
        return theta + self.gamma*theta**2/2

    def _apply_bc(self, rhs, theta): 
        if self.BC == "fixed": 
            rhs[0] = 0 
            rhs[-1] = 0 
        if self.BC == "grad": 
            rhs[0] = self.omegas[0] + self.epsilon*(self._coupling(-self.grad[0])+self._coupling(theta[1]-theta[0]))
            rhs[-1] = self.omegas[-1] +self.epsilon*(self._coupling(self.grad[1])+self._coupling(theta[-2]-theta[-1]))
        return rhs 

    def _det_rhs(self, theta): 
        d_theta_1 = np.roll(theta, 1) - theta 
        d_theta_2 = np.roll(theta, -1) - theta 
        rhs = self.epsilon*(self._coupling(d_theta_1)+self._coupling(d_theta_2))+self.omegas
        rhs = self._apply_bc(rhs, theta) 
        return rhs 

class KuramotoNNN(Kuramoto): 

    def __init__(self, epsilon, gamma, sigma, mean_omega, alpha=1, BC="PBC", grad=None):
        if BC != 'grad': 
            print('unsupported BC')
        super().__init__(epsilon, gamma, sigma, mean_omega, BC, grad)
        self.alpha = alpha

    def _det_rhs(self, theta): 
        d_theta = theta[1:]-theta[:-1]
        d_theta = np.concatenate([[self.grad[0]], d_theta, [self.grad[1]]])
        d_theta2 = d_theta[1:]+d_theta[:-1]
        d_theta2 = np.concatenate([[2*self.grad[0]], d_theta2, [2*self.grad[1]]])
        
        nn = self._coupling(d_theta[1:]) + self._coupling(-d_theta[:-1])
        nnn = self._coupling(d_theta2[2:]) + self._coupling(-d_theta2[:-2]) 
        rhs = self.epsilon*(nn + self.alpha*nnn)+self.omegas
        return rhs 
    
class KuramotoVF(Kuramoto): 
    
    def __init__(self, epsilon, gamma, sigma, mean_omega, noise=0.01, BC="PBC", grad=None):
        super().__init__(epsilon, gamma, sigma, mean_omega, BC, grad)
        self.noise = noise 
    
    def evolve(self, dt=1e-2):
        # The core function that integrates the ODEs forward. 
        
        self.res = np.zeros((self.n_frames, self.size))
        theta = np.copy(self.initial_state) 

        for i in tqdm(range(self.n_frames)):
            for j in range(int(self.step_size/dt)): 
                theta += self._rhs(theta, dt)                
            theta = theta % (2*np.pi) 
            self.res[i] = theta
                
    def _rhs(self, theta, dt): 
        d_theta_1 = np.roll(theta, 1) - theta 
        d_theta_2 = np.roll(theta, -1) - theta 
    
        rhs = self.epsilon*(self._coupling(d_theta_1)+self._coupling(d_theta_2))+self.omegas
        rhs = self._apply_bc(rhs, theta) 
        rhs *= dt 
        rhs += np.sqrt(dt)*self.noise*np.random.normal(size=(self.L))
        return rhs 



class KuramotoVFQ(KuramotoVF):
    """KuramotoVF with quenched Gaussian disorder in bond coupling strengths.

    Each bond (i, i+1) is assigned an independent coupling strength drawn from
    N(epsilon, epsilon_std) at initialisation and held fixed thereafter.
    epsilon_bonds[i] is the coupling for the bond between site i and site i+1.

    With bond_dist='gamma' the couplings are drawn instead from the Gamma
    distribution with mean epsilon and standard deviation epsilon_std, which
    is positive for any epsilon_std (the normal distribution gives negative
    couplings once epsilon_std is comparable to epsilon).
    """

    def __init__(self, epsilon, epsilon_std, gamma, sigma, mean_omega, noise=0.01, BC="PBC", grad=None,
                 bond_dist='normal'):
        super().__init__(epsilon, gamma, sigma, mean_omega, noise, BC, grad)
        self.epsilon_std = epsilon_std
        self.bond_dist = bond_dist

    def _draw_bonds(self, rs, L):
        if self.bond_dist == 'gamma' and self.epsilon_std > 0:
            # shape k and scale s with mean k s = epsilon and variance k s^2 = epsilon_std^2
            return rs.gamma((self.epsilon / self.epsilon_std) ** 2, self.epsilon_std ** 2 / self.epsilon, size=(L,))
        return self.epsilon_std * rs.normal(size=(L,)) + self.epsilon

    def initialise(self, L, T, n_frames, init=None, seed=None):
        super().initialise(L, T, n_frames, init=init, seed=seed)
        if seed is None:
            self.epsilon_bonds = self._draw_bonds(np.random, L)
        else:
            # Use seed+1 to avoid correlation with the omegas drawn in super().initialise
            rs = RandomState(MT19937(SeedSequence(seed + 1)))
            self.epsilon_bonds = self._draw_bonds(rs, L)

    def _rhs(self, theta, dt):
        d_theta_1 = np.roll(theta, 1) - theta
        d_theta_2 = np.roll(theta, -1) - theta
        epsilon_left  = np.roll(self.epsilon_bonds, 1)   # coupling of bond to left neighbour
        epsilon_right = self.epsilon_bonds                 # coupling of bond to right neighbour
        rhs = epsilon_left * self._coupling(d_theta_1) + epsilon_right * self._coupling(d_theta_2) + self.omegas
        rhs = self._apply_bc(rhs, theta)
        rhs *= dt
        rhs += np.sqrt(dt) * self.noise * np.random.normal(size=(self.L))
        return rhs

    def _apply_bc(self, rhs, theta):
        if self.BC == "fixed":
            rhs[0] = 0
            rhs[-1] = 0
        if self.BC == "grad":
            # Ghost bonds at the boundaries use the mean epsilon
            rhs[0]  = self.omegas[0]  + self.epsilon * self._coupling(-self.grad[0]) \
                                       + self.epsilon_bonds[0] * self._coupling(theta[1] - theta[0])
            rhs[-1] = self.omegas[-1] + self.epsilon_bonds[-2] * self._coupling(theta[-2] - theta[-1]) \
                                       + self.epsilon * self._coupling(self.grad[1])
        return rhs


class KuramotoVFA(KuramotoVFQ):
    """KuramotoVFQ with annealed bond disorder: couplings re-drawn every step.

    At every Euler integration step, each bond coupling is re-drawn
    independently as max(0, epsilon + epsilon_std * N(0, 1)), so the variation
    within one step is the same as in the quenched case (KuramotoVFQ with the
    negative couplings set to 0), but uncorrelated from one step to the next.
    The correlation time of the bond disorder is therefore the time step dt.
    epsilon_std = 0 recovers uniform coupling. With bond_dist='gamma' the
    couplings are re-drawn from the Gamma distribution instead (no clipping).

    The bond noise has its own random stream (seed + 2), so for the same global
    seed the temporal frequency noise is the same as in KuramotoVFQ.
    """

    def initialise(self, L, T, n_frames, init=None, seed=None):
        super().initialise(L, T, n_frames, init=init, seed=seed)
        if seed is None:
            self._bond_rs = RandomState()
        else:
            self._bond_rs = RandomState(MT19937(SeedSequence(seed + 2)))

    def _rhs(self, theta, dt):
        # Re-draw bond couplings at every step; negative couplings are set to 0
        self.epsilon_bonds = np.maximum(0, self._draw_bonds(self._bond_rs, self.L))
        return super()._rhs(theta, dt)


class KuramotoNetwork(Kuramoto):

    def initialise(self, L, T, n_frames, network_matrix, seed=None): 
        super().initialise(L, T, n_frames, seed=None)
        self.M = np.copy(network_matrix)
        self.M += np.eye(L, k=1) + np.eye(L, k=-1)

    def _det_rhs(self, theta): 
        rhs = np.copy(self.omegas)
        for i in range(self.L): 
            for j in range(self.L): 
                if self.M[i, j] > 0:
                    d_theta = theta[j] -  theta[i]
                    rhs[i] += self.epsilon*(self._coupling(d_theta))
        return rhs 
    
class Kuramoto2D(Kuramoto): 
    
    def initialise(self, Lx, Ly, T, n_frames, seed=None, init=None): 
        self.Lx = int(Lx)
        self.Ly = int(Ly)
        self.size = self.Lx*self.Ly 
        self.T = T 
        self.n_frames = int(n_frames)
        self.step_size = T/float(n_frames)

        if seed is None:
            self.omegas = self.sigma*np.random.normal(size=(Lx, Ly)) + self.mean_omega
        else: 
            rs = RandomState(MT19937(SeedSequence(seed)))
            self.omegas = self.sigma*rs.normal(size=(Lx, Ly)) + self.mean_omega 
            
        if init is not None: 
            self.initial_state = init 
        else: 
            self.initial_state = np.zeros((Lx*Ly))
             
    def _det_rhs(self, theta): 
        theta = theta.reshape((self.Lx, self.Ly))
        d_thetas = [] 
        for d in [1, -1]:
            for a in [0, 1]: 
                d_thetas.append((np.roll(theta, d, axis=a) - theta))
                
        coupling = sum(map(self._coupling, d_thetas))
        rhs = self.epsilon*coupling + self.omegas
        if self.BC == "fixed": 
            rhs[0] = 0 
            rhs[-1] = 0
        if self.BC == "grad": 
            rhs[0] = self.omegas[0] + self.epsilon*(self._coupling(-self.grad[0])+self._coupling(theta[1]-theta[0]))
            rhs[-1] = self.omegas[-1] +self.epsilon*(self._coupling(self.grad[1])+self._coupling(theta[-2]-theta[-1]))   
        return rhs.flatten()