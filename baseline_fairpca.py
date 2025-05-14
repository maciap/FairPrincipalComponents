from scipy.optimize import newton as scipynewton , brentq
import numpy as np 
import cvxpy as cp
import numpy as np
np.set_printoptions(suppress=True)
from typing import Optional, Tuple
import time 
import copy 

    
    
def fair_marginal_pca(A,B, d, Vta, Vtb):
    
    Ad=A@Vta[:d,:].T@Vta[:d,:]
    Bd=B@Vtb[:d,:].T@Vtb[:d,:]
    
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


def fair_eigenvector_sdp_v2_multiple_groups(matrices, verbosity=False):
    n=matrices[0].shape[1]
    X = cp.Variable((n, n), symmetric=True)
    x = cp.Variable((n, 1))

    # Define the objective
    z = cp.Variable()
    objective = cp.Minimize(z)
    #I = np.eye(n)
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
    
    print("primal objective value: ", z.value)
    return v, z.value




def fair_sdp_v2_multiple_groups(matrices, d):
    Vlist = []
    matrices_proj = copy.deepcopy(matrices)  # Copy the list to avoid modifying the original matrices
    all_dual_objectives = [] 
    # # # # # # # # # #
    for k in range(1, d + 1):
        v, dual_objective = fair_eigenvector_sdp_v2_multiple_groups(matrices_proj)        
        Vlist.append(v)
        all_dual_objectives.append(dual_objective)
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(v, v)
    # # # # # # # # # #
    V = np.array(Vlist)
    return V.T, all_dual_objectives




def fair_sdp_multiple_groups(matrices, d, verbosity=False):
    n=matrices[0].shape[1]
    X = cp.Variable((n, n), PSD=True)

    # Define the objective
    z = cp.Variable()
    objective = cp.Minimize(z)
    I = np.eye(n)

    # Define the constraints
    constraints = [
        cp.trace(X) <= d,
        X >> 0, I-X >> 0]
    for M in matrices:
        s1_M=np.linalg.svd(M, compute_uv=False)[0] ** 2
        constraints.append(s1_M-cp.trace(M.T @ M @ X) <= z)

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    problem.solve(verbose=verbosity)

    X=X.value
    U,s,Vt=np.linalg.svd(X)
    v=Vt[0,:]
    
    print("primal objective value: ", z.value)
    return X,  z.value 



def run_sdp_fairpca_multiple_groups(matrices, d, output_file):
    '''
    Solves the fair PCA problem using SDP for multiple groups 
    https://arxiv.org/pdf/1811.00103.pdf
    '''
    
    f_out = open(output_file + "_sdp_multiple_groups.txt", "w")
    f_out_time = open(output_file + "_time_sdp_multiple_groups.txt", "w") 
    
    time_start = time.time() 
    
    svd_results = [np.linalg.svd(matrix, full_matrices=False) for matrix in matrices]
    
    P, _ = fair_sdp_multiple_groups(matrices, d) 
    
    U, s, Vt = np.linalg.svd(P, full_matrices=False)
    f_out_time.write(str(time.time() - time_start))
    f_out_time.close() 
    
    matrices_proj = matrices.copy()

    incremental_errors = [0] * len(matrices)
    
    for i in range(1, d + 1):
        
        Vd = U[:, :i]
        Vi = U[:, (i - 1):i]
        
        svd_results_proj = [np.linalg.svd(matrix_proj, full_matrices=False) for matrix_proj in matrices_proj]
        
        Ad_values = [svd_result[1][0] ** 2 for svd_result in svd_results_proj]
        
        svd_errors = [Ad - np.linalg.norm(matrix_proj @ Vi @ Vi.T) ** 2 for Ad, matrix_proj in zip(Ad_values, matrices_proj)]
        
        for j in range(len(matrices)):
            incremental_errors[j] += svd_errors[j]
        
        Ad_st_values = [matrix @ svd_result[2][:i, :].T @ svd_result[2][:i, :] for matrix, svd_result in zip(matrices, svd_results)]
        
        fairpca_errors = [np.linalg.norm(Ad_st) ** 2 - np.linalg.norm(matrix @ Vd @ Vd.T) ** 2 for Ad_st, matrix in zip(Ad_st_values, matrices)]
        
        reconstruction_errors = [np.linalg.norm(matrix - matrix @ Vd @ Vd.T) ** 2 for matrix in matrices]

        for j in range(len(matrices_proj)):
            matrices_proj[j] = matrices_proj[j] - matrices_proj[j] @ np.outer(Vi, Vi)
        
        f_out.write(
            str(i) + "\t" +
            "\t".join(str(incremental_errors[j]) for j in range(len(matrices))) + "\t" +
            "\t".join(str(fairpca_errors[j]) for j in range(len(matrices))) + "\t" +
            "\t".join(str(reconstruction_errors[j]) for j in range(len(matrices))) + "\n"
        )
    
    f_out.close()





def run_sdp_fairpca_multiple_groups_v2(matrices, d, output_file): 

    f_out = open(output_file + "_sdp_v2_multiple_groups.txt", "w")

    svd_results = [np.linalg.svd(matrix, full_matrices=False) for matrix in matrices]

    f_out_time = open(output_file + "_sdp_v2_time_multiple_groups.txt", "w")
    time_start = time.time()
    V , _ = fair_sdp_v2_multiple_groups(matrices, d)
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




def run_sdp_fairpca(A,B,d, output_file):
    '''
    Solves the fair pca problem using SDP 
    https://arxiv.org/pdf/1811.00103.pdf
    
    '''
    
    f_out = open(output_file + "_sdp.txt", "w")
    f_out_time = open(output_file + "_time_sdp.txt", "w") 
    
    time_start = time.time() 
    Ua,sa,Vta=np.linalg.svd(A,full_matrices=False)
    Ub,sb,Vtb=np.linalg.svd(B,full_matrices=False)
    P=fair_marginal_pca(A,B,d,Vta,Vtb)
    U,s,Vt=np.linalg.svd(P,full_matrices=False)
    f_out_time.write(str(time.time() - time_start))
    f_out_time.close() 
    
    A_proj=A
    B_proj=B
    
    incremental_error_A = 0 
    incremental_error_B = 0 
    
    for i in range(1,d+1):
        
        Vd=U[:,:i]
        
        Vi = U[:,(i-1):i] 
        
        Ua_i,sa_i,Vta_i=np.linalg.svd(A_proj,full_matrices=False)
        Ub_i,sb_i,Vtb_i=np.linalg.svd(B_proj,full_matrices=False)
        
        Ad_i= sa_i[0]**2  #A_proj@Vta[0:1,:].T@Vta[0:1,:]
        Bd_i= sb_i[0]**2  #B_proj@Vtb[0:1,:].T@Vtb[0:1,:]
        
        svd_error_A =  Ad_i-np.linalg.norm(A_proj@Vi@Vi.T)**2
        svd_error_B =  Bd_i-np.linalg.norm(B_proj@Vi@Vi.T)**2
        
        incremental_error_A += svd_error_A 
        incremental_error_B += svd_error_B
        
        
        Ad=A@Vta[:i,:].T@Vta[:i,:]
        Bd=B@Vtb[:i,:].T@Vtb[:i,:]
              
        fairpca_error_A =  np.linalg.norm(Ad)**2-np.linalg.norm(A@Vd@Vd.T)**2
        fairpca_error_B =  np.linalg.norm(Bd)**2-np.linalg.norm(B@Vd@Vd.T)**2
        fairpca_reconstruction_error_A = np.linalg.norm(A - A@Vd@Vd.T)**2
        fairpca_reconstruction_error_B = np.linalg.norm(B - B@Vd@Vd.T)**2
        
        f_out.write(str(d) + "\t" + str(incremental_error_A) + "\t" + str(incremental_error_B) + "\t" + str(fairpca_error_A) + "\t" + str(fairpca_error_B)  + "\t" + str(fairpca_reconstruction_error_A) + "\t" + str(fairpca_reconstruction_error_B)  + "\n")
        
    f_out_time.close() 
        