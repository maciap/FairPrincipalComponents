import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(suppress=True)
from typing import Optional, Tuple
from root_finders import secant_method, brent_method, FairPCABisection
from scipy.optimize import newton as scipynewton , brentq
import time 
import math
import copy     
    
def multigroup_svs(A,B,d,root_finder="brent"):

    """
    Perform multigroup SVs for two groups A and B. 
    This function:
    1. Iteratively computes a set of orthogonal vectors (SV) that best capture the variance 
       in both matrices A and B, based on the multigroup SVs approach.
    2. Projects the matrices onto these components while adjusting the projection to account for balance 
       between the two groups.
    3. Allows for different root-finding methods ('brent' by default or 'bisection') to determine the optimal 
       component at each step.
    4. Returns the final orthogonal basis and the corresponding fair singular values.

    Parameters:
    -----------
    A : numpy.ndarray
        The first input matrix.
    B : numpy.ndarray
        The second input matrix.
    d : int
        The number of singular SV to consider in the analysis (rank) 
    root_finder : str, optional
        The method used for root finding when determining the optimal component. 
        Options are "brent" (default) or "bisection".

    Returns:
    --------
    V : numpy.ndarray
        A matrix where each column is one of the orthogonal vectors (SV) found by the algorithm.
   
    """

    Vlist=[]
    A_proj=A
    B_proj=B
    for k in range(1,d+1):
        
        Ua,sa,Vta=np.linalg.svd(A_proj, full_matrices=False)
        Ub,sb,Vtb=np.linalg.svd(B_proj, full_matrices=False)
        
        target_A = sa[0]**2  
        target_B = sb[0]**2  
        
        if root_finder == "bisection": 
            s,v,mu=FairPCABisection(A_proj, B_proj, target_A, 
                                    target_B).run()
        else: 
            s,v,mu=brent_method(A_proj.T @ A_proj, B_proj.T @ B_proj, target_A , 
                                target_B, verbose = False) 
     
        Vlist.append(v)
        A_proj=A_proj-A_proj@np.outer(v,v)
        B_proj=B_proj-B_proj@np.outer(v,v)

    V=np.array(Vlist)
    return V.T 
    
    


def lambda_max(matrix):
    """ Compute the largest eigenvalue and corresponding eigenvector of the given matrix. """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    max_idx = np.argmax(eigenvalues)
    return eigenvalues[max_idx], eigenvectors[:, max_idx]

def sigma_max(matrix):
    """ Compute the largest singular value of the given matrix. """
    return np.linalg.svd(matrix, compute_uv=False)[0]


def frank_wolfe_multiple_groups(matrices, d):
    """
    Apply the Frank-Wolfe optimization algorithm to compute the orthogonal basis of multigroup SVs for multiple (more than two) matrices.

    This function:
    1. Iteratively finds the vectors that best capture the variance across multiple matrices, 
       adjusting projections to maintain fairness across all groups.
    2. Returns the resulting orthogonal basis.

    Parameters:
    -----------
    matrices : list of numpy.ndarray
        A list of input matrices (groups) for which the orthogonal basis is to be computed.
    d : int
        The number of vectors to compute (rank) 

    Returns:
    --------
    V : numpy.ndarray
        A matrix where each column is one of the orthogonal vectors (SV) found by the Frank-Wolfe algorithm.
    """
    Vlist = []
    matrices_proj = copy.deepcopy(matrices)  # Copy the list to avoid modifying the original matrices
    for k in range(1, d + 1):
        mu, lmbd, v = frank_wolfe_subroutine(matrices_proj, max_iter=100, tol=1e-10)        
        Vlist.append(v)
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(v, v)
    V = np.array(Vlist)
    return V.T



def frank_wolfe_subroutine(matrices, max_iter=100, tol=1e-10):
    """
    A subroutine of the Frank-Wolfe optimization algorithm to find the optimal vector for projection.

    This function:
    1. Iteratively computes the combined matrix from the input matrices.
    2. Finds the largest eigenvalue and corresponding eigenvector of this combined matrix.
    3. Performs gradient descent to optimize the vector for projection.

    Parameters:
    -----------
    matrices : list of numpy.ndarray
        A list of input matrices (groups).
    max_iter : int, optional
        The maximum number of iterations for the Frank-Wolfe algorithm (default is 100).
    tol : float, optional
        The tolerance level for convergence (default is 1e-10).

    Returns:
    --------
    u : numpy.ndarray
        The optimized weight vector for combining the matrices (i.e., mu in the paper) 
    lam : float
        The largest eigenvalue of the combined matrix. (i.e., lambda in the paper) 
    x_max : numpy.ndarray
        The output vector 
    """

    sigma_squares=[sigma_max(m)**2 for m in matrices]
    n = len(matrices)
    u = np.ones(n) / n  # Initialize u to be evenly distributed
    A_matrices = [m.T @ m for m in matrices]

    # Start iterations
    for k in range(max_iter):
        # Compute the combined matrix and find its largest eigenvalue and eigenvector
        combined_matrix = sum(u[i] * A_matrices[i] for i in range(n))
        mu, x_max = lambda_max(combined_matrix)

        # Compute gradients for each u_i
        gradients = np.array([sigma_squares[i] - x_max.T @ A_matrices[i] @ x_max for i in range(n)])

        # Direction determination: find the smallest component of the gradient
        s = np.argmax(gradients)
        direction = np.zeros(n)
        direction[s] = 1

        # Line search or fixed step size (here we use a simple fixed step size)
        gamma_k = 2 / (k + 2)

        # Update u
        u_next = u + gamma_k * (direction - u)

        # Convergence check
        if np.linalg.norm(u_next - u) < tol:
            print("Convergence reached after {} iterations.".format(k + 1))
            break

        # Update u for the next iteration
        u = u_next

    lam = lambda_max(sum(u[i] * A_matrices[i] for i in range(n)))[0]
    # Compute the objective function value
    objective_value = sum(u[i] * sigma_squares[i] for i in range(n)) - mu
    return u, lam, x_max



def multigroup_sdp(matrices, d):
    """
    Perform multigroup SVs using the Semi-Definite Programming (SDP) approach to compute
    an orthogonal basis for multiple matrices.

    This function:
    1. Iteratively applies an SDP-based method to find the best projection vector for the given matrices.
    2. Projects each matrix onto the computed vector and updates the matrices by removing the projected component.
    3. Constructs and returns the orthogonal basis formed by the computed vectors.

    Parameters:
    -----------
    matrices : list of numpy.ndarray
        A list of input matrices for which the orthogonal basis is to be computed.
    d : int
        The number of vectors to compute (rank).

    Returns:
    --------
    V : numpy.ndarray
        A matrix where each column is one of the orthogonal vectors (SV) found by the SDP-based approach.
    """
    Vlist = []
    matrices_proj = copy.deepcopy(matrices)  # Copy the list to avoid modifying the original matrices
    for k in range(1, d + 1):
        v, dual_objective = multigroup_vector_sdp(matrices_proj)        
        Vlist.append(v)
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(v, v)
    V = np.array(Vlist)
    return V.T

    

def multigroup_vector_sdp(matrices, verbosity=False):
    """
    Compute the multigroup SVs for multiple matrices using Semi-Definite Programming (SDP).

    This function:
    1. Sets up an SDP problem to find a vector that minimizes the maximum variance across the input matrices.
    2. Constructs a block matrix and applies the necessary constraints to ensure the solution is a valid projection vector.
    3. Solves the SDP problem and extracts the leading eigenvector of the resulting solution matrix.

    Parameters:
    -----------
    matrices : list of numpy.ndarray
        A list of input matrices for which the optimal projection vector is to be computed.
    verbosity : bool, optional
        If True, prints detailed information during the SDP solving process (default is False).

    Returns:
    --------
    v : numpy.ndarray
        The optimal projection vector (SV) computed by the SDP approach.
    dual_objective : float
        The value of the objective function after solving the SDP problem.
    """
    n=matrices[0].shape[1]
    X = cp.Variable((n, n), symmetric=True)
    x = cp.Variable((n, 1))

    # Define the objective
    z = cp.Variable()
    objective = cp.Minimize(z)
    block_matrix = cp.bmat([[X, x], [x.T, cp.Constant([[1]])]])
    constraints = [block_matrix >> 0,cp.trace(X) <= 1]
    
    for M in matrices:
        s1_M=np.linalg.svd(M, compute_uv=False)[0] ** 2
        constraints.append(s1_M-cp.trace(M.T @ M @ X) <= z)

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    problem.solve(verbose=verbosity)

    X=X.value
    U,s,Vt=np.linalg.svd(X)
    v=Vt[0,:]
    
    return v, z.value
    
    
    
def run_multigroup_svd(A, B, d, output_file): 
    """
    
    The function performs the experiments for multigroup SVs for two matrices A and B, compute various reconstruction errors and singular values. 
    The function serves as an example, demonstrating how different losses are computed for multigroup SVs.

    This function:
    1. Computes the standard SVD for matrices A and B.
    2. Uses a multigroup SVD approach to compute a common basis (V) and the corresponding singular values.
    3. Iteratively projects A and B onto increasing dimensions of V, calculating reconstruction errors, 
       incremental SVD errors, and updates projections for the next iteration.
    4. Saves the computed errors and singular values to specified output files.

    Parameters:
    -----------
    A : numpy.ndarray
        The first input matrix for SVs.
    B : numpy.ndarray
        The second input matrix for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file : str
        The base name for the output files where results will be saved.

    Output Files:
    -------------
    1. output_file.txt
       - Contains incremental SVD errors, standard SVD errors, and reconstruction errors for A, B, and the combined matrix C.
    2. output_file_time.txt
       - Records the time taken to compute the fair SVD.

    Returns:
    --------
    None
    """
    
    
    f_out = open(output_file + ".txt", "w")

    
    Ua_st,sa_st,Vta_st=np.linalg.svd(A,full_matrices=False)
    Ub_st,sb_st,Vtb_st=np.linalg.svd(B,full_matrices=False)
    
    f_out_time = open(output_file + "_time.txt", "w") 
    time_start = time.time() 
    V = multigroup_svs(A,B,d)
    f_out_time.write(str(time.time() - time_start))
    f_out_time.close() 
    
    
    # write results 
    A_proj=A
    B_proj=B
    
    incremental_error_A = 0 
    incremental_error_B = 0 
    
    C = np.vstack((A, B))

    for i in range(1,d+1):
        
        Vd=V[:,:i]
        
        Vi = V[:,(i-1):i] 
        
        Ua,sa,Vta=np.linalg.svd(A_proj,full_matrices=False)
        Ub,sb,Vtb=np.linalg.svd(B_proj,full_matrices=False)
        
        Ad= sa[0]**2
        Bd= sb[0]**2 
        
        svd_error_A =  Ad-np.linalg.norm(A_proj@Vi@Vi.T)**2
        svd_error_B =  Bd-np.linalg.norm(B_proj@Vi@Vi.T)**2
        
        incremental_error_A += svd_error_A 
        incremental_error_B += svd_error_B
        
        Ad_st=A@Vta_st[:i,:].T@Vta_st[:i,:]
        Bd_st=B@Vtb_st[:i,:].T@Vtb_st[:i,:]
        
        svd_error_A_st =  np.linalg.norm(Ad_st)**2-np.linalg.norm(A@Vd@Vd.T)**2
        svd_error_B_st =  np.linalg.norm(Bd_st)**2-np.linalg.norm(B@Vd@Vd.T)**2
        
        reconstruction_error_A = np.linalg.norm(A - A@Vd@Vd.T)**2
        reconstruction_error_B = np.linalg.norm(B - B@Vd@Vd.T)**2
        reconstruction_error = np.linalg.norm(C - C@Vd@Vd.T)**2
        
        A_proj=A_proj-A_proj@np.outer(Vi,Vi) # re-computing 
        B_proj=B_proj-B_proj@np.outer(Vi,Vi)

        f_out.write(str(i)  + "\t" + str(incremental_error_A) + "\t" + str(incremental_error_B) + "\t" + str(svd_error_A_st) + "\t" + str(svd_error_B_st)  + "\t" + str(reconstruction_error_A) + "\t" + str(reconstruction_error_B)  +"\t" + str(reconstruction_error) + "\n")        
       
    f_out_time.close() 
    f_out.close()
        
    

def run_frank_wolfe_multiple_groups(matrices, d, output_file): 

    f_out = open(output_file + "_fw_multiple_groups.txt", "w")

    svd_results = [np.linalg.svd(matrix, full_matrices=False) for matrix in matrices]

    f_out_time = open(output_file + "_fw_time_multiple_groups.txt", "w")
    time_start = time.time()
    V = frank_wolfe_multiple_groups(matrices, d)
    f_out_time.write(str(time.time() - time_start))
    f_out_time.close()

    matrices_proj = matrices.copy()

    incremental_errors = [0] * len(matrices)

    for i in range(1, d + 1):
        
        Vd = V[:, :i]
        Vi = V[:, (i - 1):i]
        
        svd_results_proj = [np.linalg.svd(matrix_proj, full_matrices=False) for matrix_proj in matrices_proj]
        
        Ad_values = [svd_result[1][0] ** 2 for svd_result in svd_results_proj]
        
        svd_errors = [Ad - np.linalg.norm(matrix_proj @ Vi @ Vi.T) ** 2 for Ad, matrix_proj in zip(Ad_values, matrices_proj)]
        
        for j in range(len(matrices)):
            incremental_errors[j] += svd_errors[j]
        
        Ad_st_values = [matrix @ svd_result[2][:i, :].T @ svd_result[2][:i, :] for matrix, svd_result in zip(matrices, svd_results)]
        
        svd_errors_st = [np.linalg.norm(Ad_st) ** 2 - np.linalg.norm(matrix @ Vd @ Vd.T) ** 2 for Ad_st, matrix in zip(Ad_st_values, matrices)]
        
        reconstruction_errors = [np.linalg.norm(matrix - matrix @ Vd @ Vd.T) ** 2 for matrix in matrices]

        for j in range(len(matrices_proj)):
            matrices_proj[j] = matrices_proj[j] - matrices_proj[j] @ np.outer(Vi, Vi)
        
        f_out.write(
            str(i) + "\t" +
            "\t".join(str(incremental_errors[j]) for j in range(len(matrices))) + "\t" +
            "\t".join(str(svd_errors_st[j]) for j in range(len(matrices))) + "\t" +
            "\t".join(str(reconstruction_errors[j]) for j in range(len(matrices))) + "\n"
        )
    
    f_out.close()


    

def frank_wolfe_subroutine_complete_output(matrices, max_iter=1000, tol=1e-5):
    sigma_squares=[sigma_max(m)**2 for m in matrices]
    n = len(matrices)
    mu = np.ones(n) / n  # Initialize u to be evenly distributed
    A_matrices = [m.T @ m for m in matrices]

    # Start iterations
    for k in range(max_iter):
        # Compute the combined matrix and find its largest eigenvalue and eigenvector
        combined_matrix = sum(mu[i] * A_matrices[i] for i in range(n))
        lamda, x_max = lambda_max(combined_matrix)

        # Compute gradients for each u_i
        gradients = np.array([sigma_squares[i] - x_max.T @ A_matrices[i] @ x_max for i in range(n)])

        # Direction determination: find the smallest component of the gradient
        s = np.argmax(gradients)
        direction = np.zeros(n)
        direction[s] = 1

        # Line search or fixed step size (here we use a simple fixed step size)
        gamma_k = 2 / (k + 2)

        # Update u
        mu_next = mu + gamma_k * (direction - mu)

        # Convergence check
        if np.linalg.norm(mu_next - mu) < tol:
            print("Convergence reached after {} iterations.".format(k + 1))
            break

        # Update u for the next iteration
        mu = mu_next

    lamda = lambda_max(sum(mu[i] * A_matrices[i] for i in range(n)))[0]
    # Compute the objective function value
    objective_value = sum(mu[i] * sigma_squares[i] for i in range(n)) - lamda
    print("frank wolfe objective value: ", objective_value)
    return mu, lamda, x_max, objective_value



def frank_wolfe_multiple_groups_complete_output(matrices, d):
    Vlist = []
    matrices_proj = copy.deepcopy(matrices)  # Copy the list to avoid modifying the original matrices
    # # # # # # # # # #
    all_mus = [] 
    all_objectives = [] 
    for k in range(1, d + 1):
        mu, lmbd, v, obj_dual = frank_wolfe_subroutine_complete_output(matrices_proj, max_iter=1000, tol=1e-10)       
        Vlist.append(v)
        all_mus.append(mu) 
        all_objectives.append(obj_dual)

        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(v, v)
        
    # # # # # # # # # #
    V = np.array(Vlist)
    return V.T, all_mus, all_objectives

