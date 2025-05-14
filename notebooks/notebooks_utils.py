import numpy as np 
import copy 
import os 
import sys
parent_dir = os.path.abspath(os.path.join(os.getcwd(), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from fairsvslib import lambda_max, sigma_max, multigroup_svs
from typing import Optional, Tuple
from sklearn.cluster import KMeans
import cvxpy as cp
import cProfile
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D


def generate_and_cluster_matrix(n_clusters: int, data_shape: tuple, seed: int = None):
    """
    Generates a matrix with i.i.d. standard Gaussian entries,
    then applies KMeans clustering to the rows, and returns a list of 
    submatrices (cluster_size x data_shape[1]), one for each cluster.

    Parameters:
        n_clusters (int): Number of clusters for KMeans.
        data_shape (tuple): Shape of the data matrix. 
        seed (int, optional): Random seed for reproducibility.

    Returns:
        List[np.ndarray]: List of submatrices (one per cluster).
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate matrix with i.i.d. Gaussian entries
    data = np.random.randn(data_shape[0], data_shape[1])
    
    # Apply KMeans clustering to rows
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
    labels = kmeans.fit_predict(data)

    # Partition data into submatrices by cluster
    clusters = [data[labels == i] for i in range(n_clusters)]
    
    return clusters
    

def generate_guassian_datasets_by_group(max_groups=25, data_shape = (250, 100)): 
    """
    Generates data matrices with i.i.d. Gaussian entries partioned into an increasing number of groups, 
    from 3 to max_groups.
    
    Parameters:
        max_groups (int): maximum number of groups in the data.
        data_shape (tuple): Shape of all the data matrices. 

    Returns:
        List[List]: List of all datasets, where each dataset is a list of submatrices with each submatrices 
        corresponding to a group in the data. 
    """

    # Loop over the number of groups and generate all datasets used in the experiments 
    alldata = [] 
    for n_groups in range(3, max_groups + 1): 
        result = generate_and_cluster_matrix(n_clusters=n_groups, data_shape=data_shape, seed=42)
        while len(result) != n_groups:
            result = generate_and_cluster_matrix(n_clusters=n_groups, data_shape=data_shape, seed=42)
        alldata.append(result) 
    return alldata



def frank_wolfe_multiple_groups(matrices, d, return_basis_only = True):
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
    return_basis_only: bool
        If True, return only the multigroup singular vectors 

    Returns:
    --------
    V : numpy.ndarray
        A matrix where each column is one of the orthogonal vectors (SV) found by the Frank-Wolfe algorithm.
    """
    Vlist = []
    if not return_basis_only: 
        all_mus = [] 
        all_objectives = [] 
        
    matrices_proj = copy.deepcopy(matrices)  # Copy the list to avoid modifying the original matrices
    for k in range(1, d + 1):
        mu, lmbd, v , obj_dual = frank_wolfe_subroutine(matrices_proj, max_iter=100, tol=1e-10)        
        Vlist.append(v)
        if not return_basis_only:
            all_mus.append(mu) 
            all_objectives.append(obj_dual)
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(v, v)
    V = np.array(Vlist)

    if return_basis_only: 
        return V.T
    else: 
        return V.T , all_mus , all_objectives


def frank_wolfe_subroutine(matrices, max_iter=1000, tol=1e-5):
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
    objective_value: float
        The optimal value of the objective function
    """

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
   
    return mu, lamda, x_max, objective_value



def compute_z_objectives(V, matrices, d): 
    ''' Compute maximum over groups of  squared singular value minus 
    projection onto fair singular vector norm 
    
    Parameters:
    -----------
    V : numpy.ndarray
    Basis vectors  
    matrices : list of numpy.ndarray
        A list of input matrices (groups)
    d : int 
    Target rank 

    Returns:
    --------
    all_zs: List 
    Maximums over groups of  squared singular value minus 
    projection onto fair singular vector norm    
    '''

    all_zs = [] 
    matrices_proj = copy.deepcopy(matrices) 

    for j in range(1,d+1): 

        Vi = V[:,(j-1):j]


        current_max = float("-inf") 
        for i, mat in enumerate(matrices_proj): 

            _,s,_ = np.linalg.svd(matrices_proj[i], full_matrices = False) 
            first_singular_value_squared = s[0]**2 
            
            norm_value = np.linalg.norm(matrices_proj[i] @ np.outer(Vi, Vi)) ** 2 
            z = first_singular_value_squared - norm_value
            if z > current_max: 
                current_max = z 

        # update solution 
        all_zs.append(current_max) 
        # udpate projected matrices 
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(Vi, Vi)
        
    return all_zs 


def project_point_onto_plane(point, u, v):
    """Project a point onto the plane spanned by vectors u and v (through the origin).
    Parameters:
    -----------
    point: numpy.ndarray
    point to project 
    u: numpy.ndarray
    First vector in projection basis  
    point: numpy.ndarray
    Second vector in projection basis  
    Returns:
    --------
    proj: numpy.ndarray 
    Projection 
    """
    U = np.column_stack((u, v))
    proj = U @ np.linalg.pinv(U.T @ U) @ U.T @ point
    return proj

def plot_3d_with_subspace(A, B, subspace_points, final_vector, tit, elev=25, azim = 45):
    ''' Plot 3D data, highlighting a subspace. 

    Parameters:
    -----------
    A : numpy.ndarray
    first group data 
    B: numpy.ndarray
    second group data     
    subspace_points:  list of numpy.ndarray
    basis vectors of the $2$-dimensional subspace 
    final_vector: numpy.ndarray
    basis vector of the $1$-dimensional subspace 
    '''
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot points A (red) and B (blue)
    if A is not None:
        ax.scatter(A[:, 0], A[:, 1], A[:, 2], c='red', s=60, label='Points from A')
    if B is not None:
        ax.scatter(B[:, 0], B[:, 1], B[:, 2], c='blue', s=60, label='Points from B')

    # Subspace vectors
    u, v = subspace_points

    # Adaptive plane size based on data
    all_points = np.vstack([A, B, final_vector])
    max_point_norm = np.max(np.linalg.norm(all_points, axis=1))
    L = max_point_norm * 1.2

    uu, vv = np.meshgrid(np.linspace(-L, L, 30), np.linspace(-L, L, 30))
    plane = np.array([uu * u[i] + vv * v[i] for i in range(3)])
    ax.plot_surface(plane[0], plane[1], plane[2], alpha=0.3, color='green')

    # Subspace basis vectors from origin
    ax.quiver(0, 0, 0, *u, color='green', label='2D-Subspace Basis Vectors', linewidth=1.5)
    ax.quiver(0, 0, 0, *v, color='darkgreen',  linewidth=1.5)

    # Projections from A
    for point in A:
        proj = project_point_onto_plane(point, u, v)
        ax.plot(*zip(point, proj), linestyle='dashed', color='red', linewidth=1)

    # Projections from B
    for point in B:
        proj = project_point_onto_plane(point, u, v)
        ax.plot(*zip(point, proj), linestyle='dashed', color='blue', linewidth=1)

    # Final vector and its projection
    if final_vector is not None:
        ax.quiver(0, 0, 0, *final_vector, color='black', linewidth=2, label='1-D Subspace Basis Vector' +  " " + r"($u_1$)")
        proj_final = project_point_onto_plane(final_vector, u, v)
        #print("Projection of u1 onto 2D subspace:", proj_final)
        ax.quiver(0, 0, 0, *proj_final, color='gray', linewidth=2, linestyle='dashed', label="Projection of " + r"$u_1$" + " onto 2D subspace")
        # Line connecting the tip of u1 to its projection
        ax.plot(*zip(final_vector, proj_final), linestyle='dashed', color='black', linewidth=1)

    # Set positive-only axes
    max_val = np.max(all_points) * 1.1
    ax.set_xlim([0, max_val])
    ax.set_ylim([0, max_val])
    ax.set_zlim([0, max_val])

    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    ax.set_title(tit) 
    ax.legend()
    ax.view_init(elev=elev, azim=azim)
    plt.tight_layout()
    plt.show()


def toy_example3D_fairPCA(A,B):
    ''' Carry out the simple experiment to demonstrate the lack of consistency of the 
    Fair PCA method. 

    Parameters:
    -----------
    A : numpy.ndarray
    first group data 
    B: numpy.ndarray
    second group data     
    '''
        
    d=2

    # Here compute the best low-rank per-group approximations, needed for the loss function
    Ua,sa,Vta=np.linalg.svd(A,full_matrices=False)
    Ub,sb,Vtb=np.linalg.svd(B,full_matrices=False)
    Ad=A@Vta[:d,:].T@Vta[:d,:]
    Bd=B@Vtb[:d,:].T@Vtb[:d,:]

    # Get the FAIR-PCA solution
    X=fair_marginal_pca(A,B,Ad,Bd,d)
    U,s,Vt=np.linalg.svd(X,full_matrices=False)

    # Get a rank-d solution using SVD, according to the Samadi et al. framework
    V=Vt[:d,:].T
    # Multiply by -1 to get the symmetric solution (since np.linalg.svd returns negative solutions for points in the positive quadrant)
    v1=-1*V[:,0]
    v2=-1*V[:,1]

    print("FAIR-PCA Basis Vectors of 2-D Subspace:")
    print("v1 =", np.array2string(v1, precision=4, separator=', '))
    print("v2 =", np.array2string(v2, precision=4, separator=', '))

    
    # Get the Samadi et al. solution for d=1, get a rank-1 solution using SVD
    X=fair_marginal_pca(A,B,Ad,Bd,1)
    U,s,Vt=np.linalg.svd(X,full_matrices=False)
    V=Vt[:d,:].T
    u1=-1*V[:,0]

    print("FAIR-PCA Basis Vector Of 1-D Subspace: ")
    print("u1 =", np.array2string(u1, precision=4, separator=', '))

    # Plot the data and the found axes
    plot_3d_with_subspace(A,B,[v1,v2],u1, tit = "FAIR-PCA lacks consistency")


def toy_example3D_multigroupSVS(A,B):
    ''' Carry out the simple experiment to demonstrate the consistency of the 
    Multigroup SVs method. 

    Parameters:
    -----------
    A : numpy.ndarray
    first group data 
    B: numpy.ndarray
    second group data     
    '''
    
    # Compute the rank-2 solution 
    V=multigroup_svs(A,B,2)
    v1=-1*V[:,0]
    v2=-1*V[:,1]

    print("Multigroup SVs Basis Vectors of 2-D Subspace:")
    print("v1 =", np.array2string(v1, precision=4, separator=', '))
    print("v2 =", np.array2string(v2, precision=4, separator=', '))

    # Compute the rank-1 solution 
    u1=multigroup_svs(A,B,1)
    u1=-1*V[:,0]

    print("Multigroup SVs Basis Vector Of 1-D Subspace: ")
    print("u1 =", np.array2string(u1, precision=4, separator=', '))
    
    # Plot the data and the found axes
    plot_3d_with_subspace(A,B,[v1,v2],u1, tit = "Multigoup SVs guarantees consistency") 

def fair_marginal_pca(A,B,Ad,Bd,d):
    ''' Solve the SDP relaxation of Samadi et al. 
    """Project a point onto the plane spanned by vectors u and v (through the origin).
    Parameters:
    -----------
    A: numpy.ndarray
    First group data
    B: numpy.ndarray
    Second group data
    Ad: numpy.ndarray
    Rank-d approximation of A 
    Bd: numpy.ndarray
    Rank-d approximation of B 
    d: int 
    Target rank 
    
    Returns:
    --------
    X  numpy.ndarray
    SDP solution  
    """
    

    '''
    
    n=A.shape[1]
    norm_Ad=np.linalg.norm(Ad)**2
    norm_Bd=np.linalg.norm(Bd)**2
    
    X = cp.Variable((n, n), PSD=True)

    # Define the objective
    z = cp.Variable()
    objective = cp.Minimize(z)
    I = np.eye(n)

    # Define the constraints
    constraints = [
        cp.trace(X) <= d,
        X >> 0, I-X >> 0 ,
        norm_Ad-cp.trace(A.T @ A @ X) <= z,
        norm_Bd-cp.trace(B.T @ B @ X) <= z
    ]

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    problem.solve()

    X=X.value
    
    
    return X 





    