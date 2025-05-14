from scipy.optimize import newton as scipynewton , brentq
import numpy as np 
import cvxpy as cp
import numpy as np
np.set_printoptions(suppress=True)
from typing import Optional, Tuple


def f(mu: float, AtA: np.ndarray, BtB: np.ndarray, Ra: float, Rb: float) -> float: 
    ''' 
    Compute quadratic function Q(x) ´
   
    Returns: 
        - Q(x) 
    '''
    mat = mu * AtA + (1 - mu) * BtB 
    U,s,Vt=np.linalg.svd(mat, full_matrices=True)
    x=Vt[0,:]
    return x.T @ AtA @ x - x.T @ BtB @ x - Ra + Rb


def f_prime(mu: float, AtA: np.ndarray, BtB: np.ndarray, Ra: float, Rb: float) -> float: 
    ''' 
    Compute first derivative quadratic function Q(x) 
   
    Returns: ´
        - Q'(x) 
    '''
    raise NotImplementedError("This function is not implemented yet")
    
    
def secant_method(x0, AtA, BtB, Ra, Rb, verbose = False):
    ''' 
    Implement the root-finding secant method 
   '''
    if verbose: 
        mu_rootr, r  = scipynewton(f, x0, fprime=None, args = (AtA, BtB, Ra, Rb), full_output=True)
        print("Convergence status: ") 
        print(r) 
    else: 
        mu_root = scipynewton(f, x0, fprime=None, args = (AtA, BtB, Ra, Rb))
        
    C=mu_root * AtA + (1 - mu_root) * BtB
    eigv = first_eig(C) 
    lambd=np.sqrt(eigv.T@C@eigv)
    
    return lambd, eigv, mu_root  


def first_eig(mat: np.ndarray) -> np.ndarray:
    U,s,Vt=np.linalg.svd(mat, full_matrices=True)
    v=Vt[0,:]
    return v 


def newton_method(x0, AtA, BtB, Ra, Rb, verbose = False):
    ''' 
    Implement the root-finding secant method 
   '''
    if verbose: 
        mu_root, r  = scipynewton(f, x0, fprime=f_prime, args = (AtA, BtB, Ra, Rb), full_output=True)
        print("Convergence status: ") 
        print(r) 
    else: 
        mu_root = scipynewton(f, x0, fprime=f_prime, args = (AtA, BtB, Ra, Rb))
    
    C=mu_root * AtA + (1 - mu_root) * BtB
    eigv = first_eig(C) 
    lambd=np.sqrt(eigv.T@C@eigv)
    return lambd, eigv, mu_root 



def brent_method(AtA, BtB, Ra, Rb, verbose = False):
    ''' 
    Implement the root-finding brent's method 
   '''
    if verbose: 
        mu_root, r  = brentq(f, 0, 1, args = (AtA, BtB, Ra, Rb), full_output=True)
        print("Convergence status: ") 
        print(r) 
    else: 
        mu_root = brentq(f, 0, 1,   args = (AtA, BtB, Ra, Rb))
    
    C=mu_root * AtA + (1 - mu_root) * BtB
    eigv = first_eig(C) 
    lambd=np.sqrt(eigv.T@C@eigv)
    return lambd, eigv, mu_root 



def newton_method(x0, AtA, BtB, Ra, Rb, verbose = False):
    ''' 
    Implement the root-finding secant method 
   '''
    if verbose: 
        mu_root, r  = scipynewton(f, x0, fprime=f_prime, args = (AtA, BtB, Ra, Rb), full_output=True)
        print("Convergence status: ") 
        print(r) 
    else: 
        mu_root = scipynewton(f, x0, fprime=f_prime, args = (AtA, BtB, Ra, Rb))
    
    C=mu_root * AtA + (1 - mu_root) * BtB
    eigv = first_eig(C) 
    lambd=np.sqrt(eigv.T@C@eigv)
    return lambd, eigv, mu_root 




class FairPCABisection(): 
    def __init__(self, A, B, Ra, Rb):
        self.A = A 
        self.B = B 
        self.AtA = A.T @ A # symmetric multiplication optimized internally by numpy 
        self.BtB = B.T @ B 
        self.Ra = Ra
        self.Rb = Rb
        
    
    def run(self,  num_iterations: int = 100000, tol: float = 1e-3, verbose: str = False) -> Tuple[np.ndarray, float]: 
        '''
        Implement search via bisection. 
        Args: 
            - num_iterations: maximum number of iterations.  
            - tol: tolerance value to determine solution (mu is a solution if |f(mu)| < tol). 
            - verbose: print information on the algorithm execution
            
        Return: 
            - current_x : final solution eigenvector 
            - mu_mid : final solution mu 
        '''
        
        mu_low = 0
        mu_high = 1
        
        self.current_x = None # used as starting point in power method 
        self.verbose = verbose 
        
        #if verbose: # by default only running this test for verbose mode 
        quadratic_low = self.compute_quadratic(mu_low)
        quadratic_high = self.compute_quadratic(mu_high) 
                
        if quadratic_low * quadratic_high > 0:
            #print("quadratic low " + str(quadratic_low)) 
            #print("quadratic_high " + str(quadratic_high)) 
            if quadratic_low < 0.0001 and quadratic_high < 0.0001: 
                quadratic_low = -1 * quadratic_low
                quadratic_high = quadratic_high 
            else:
                raise ValueError("Function must have opposite signs at the interval endpoints")
    
    
        for itr in range(num_iterations): 
            mu_mid = (mu_low + mu_high) / 2
            quadratic_mid = self.compute_quadratic(mu_mid) 
            if np.abs(quadratic_mid) < tol: 
                # found solution 
                if verbose: 
                    print(f"Found exact solution up to tolerance {tol}")
                eigv=self.current_x
                C=mu_mid * self.AtA + (1 - mu_mid) * self.BtB
                lamda=np.sqrt(eigv.T@C@eigv)
                return lamda, self.current_x, mu_mid 
            elif quadratic_mid * self.compute_quadratic(mu_high) < 0: 
                # move to the right 
                mu_low = mu_mid 
            elif quadratic_mid * self.compute_quadratic(mu_low) < 0: 
                # move to the left 
                mu_high = mu_mid 
            
            
        if verbose: 
            print(f"Maximum number of iteration reached. Failed to find exact solution up to tolerance {tol}")
        
        return None, self.current_x, mu_mid 
        
        
    def compute_quadratic(self, mu: float) -> float: 
        ''' 
        Compute quadratic function Q(x) given x (auxiliary function used by @compute_quadratic)
        Args: 
            mu: float value of convex combination parameter 
            
        Returns: 
            - Q(x) 
        '''
        mat = mu * self.AtA + (1 - mu) * self.BtB 
        x = self.power_iteration(mat)
        self.current_x = x # update current eigenvector used as starting point for the next one 
        return self.compute_quadratic_for_x(x) 
        
        
    def compute_quadratic_for_x(self, x: np.ndarray) -> float: 
        ''' 
        Compute quadratic function Q(x) given x (auxiliary function used by @compute_quadratic)
        Args: 
            x: array given as input to quadratic Q(x) 
            
        Returns: 
            - Q(x) 
        '''
        return x.T @ self.AtA @ x - x.T @ self.BtB @ x - self.Ra + self.Rb
        

    def power_iteration(self, mat: np.ndarray) -> np.ndarray:
         U,s,Vt=np.linalg.svd(mat, full_matrices=True)
         v=Vt[0,:]
         return v 
                
    def power_iteration2(self, mat: np.ndarray, bk : np.ndarray = None, num_iterations: int = 1000, tol: float = 1e-3, verbose: str=False) -> np.ndarray:
        
        '''
        Implement the power iteration method to find the dominant eigenpair for a fixed value of mu. 
        Args: 
            - mat: matrix whose dominant eigenpair is sought. 
            - bk: initial eigenvector. 
            - num_iteration: maximum number of iterations.
            - tol: tolerance value for convergence monitoring. 
            
        Returns: 
            - bk: dominant eigenvector.
        
        '''
        #initialization 
        if bk is None: 
            bk = np.random.rand(mat.shape[1])
       
        for itr in range(num_iterations):
            # store previous vector 
            bk_prev = bk.copy() 
            # update eigenvector 
            prod = np.dot(mat, bk)
                        
            bk =  prod /  np.linalg.norm(prod)
            
            # convergence check 
            if np.all(np.abs(bk - bk_prev) < tol): 
                #if self.verbose: 
                #    print(f"Convergence of power method took {itr} steps.")
                break 
            
        # Compute the updated approximation for the largest eigenvalue 
        #lam = (x.T @ A @ x) / (x.T @ x) 
        if self.verbose: 
            if itr==num_iterations-1: 
                print("Convergence of power method failed.")
        return bk