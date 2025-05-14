from baseline_fairpca import fair_sdp_v2_multiple_groups
from fairsvslib import frank_wolfe_multiple_groups_complete_output, sigma_max, lambda_max
import sys
from sklearn import datasets
import pandas as pd 
import numpy as np 
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import fetch_openml
from surprise import Reader, Dataset, SVD
from sklearn.preprocessing import StandardScaler
import os 
import preprocess_separately
import copy 
from data_utils import fair_dataset_loader_duality

def generate_matrix(m, n):
    return np.random.randn(m, n)

def run_experiment_wrapper(matrices, d, output_file_base):
    ''' Run experiment for different methods to measure duality gap. 
    Parameters:
    -----------
    matrices : numpy.ndarray
        The input matrices for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file_base : str
        The base name for the output files where results will be saved with suitable extensions.    
    '''
    run_experiment(matrices , d, output_file_base)
    #run_experiment_sdp_v2(matrices , d, output_file_base)

def run_experiment(matrices , d, output_file_base):   
    '''
    Run experiment for the Frank-Wolfe method. 

    Parameters:
    -----------
    matrices : numpy.ndarray
        The input matrices for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file_base : str
        The base name for the output files where results will be saved with suitable extensions.    
    '''
    
    f_out = open(output_file_base + "_duality_gaps.txt", "w")
    f_pri = open(output_file_base + "_primal_zs.txt", "w")
    f_dua = open(output_file_base + "_dual_zs.txt", "w")
    
    # dual 
    V_dual, allmus, dual_objectives = frank_wolfe_multiple_groups_complete_output(matrices, d) # dual
        
    primal_objectives =  compute_z_objectives(V_dual, matrices, d)
   
    duality_gaps = [primal_objectives[j] - dual_objectives[j] for j in range(len(primal_objectives))]

    # write results 
    for i in range(d): 
        f_out.write(
            str(i) + "\t" + str(duality_gaps[i]) + "\n"
        )

    # write results 
    for i in range(d): 
        f_pri.write(
            str(i) + "\t" + str(primal_objectives[i]) + "\n"
        )
        f_dua.write(
            str(i) + "\t" + str(dual_objectives[i]) + "\n"
        )

    f_out.close() 
    f_pri.close() 
    f_dua.close() 


def run_experiment_sdp_v2(matrices , d, output_file_base):    
    '''
    Run experiment for the SDP-based method. 
    
    Parameters:
    -----------
    matrices : numpy.ndarray
        The input matrices for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file_base : str
        The base name for the output files where results will be saved with suitable extensions.    
    '''


    f_out = open(output_file_base + "_duality_gaps_sdp.txt", "w")
    f_pri = open(output_file_base + "_primal_zs_sdp.txt", "w")
    f_dua = open(output_file_base + "_dual_zs_sdp.txt", "w")
    
    # dual 
    V_dual, dual_objectives = fair_sdp_v2_multiple_groups(matrices, d) # dual

    primal_objectives =  compute_z_objectives(V_dual, matrices, d)
 
    # compute duality gaps
    duality_gaps = [primal_objectives[j] - dual_objectives[j] for j in range(len(primal_objectives))]

    # write results 
    for i in range(d): 
        f_out.write(
            str(i) + "\t" + str(duality_gaps[i]) + "\n"
        )

    # write results 
    for i in range(d): 
        f_pri.write(
            str(i) + "\t" + str(primal_objectives[i]) + "\n"
        )
        f_dua.write(
            str(i) + "\t" + str(dual_objectives[i]) + "\n"
        )

    f_out.close() 
    f_pri.close() 
    f_dua.close() 
    

def compute_dual_objective(matrices, V, all_mus_over_d, d): 
    '''
    Compute dual objectives 
    Parameters:
    -----------
    matrices : numpy.ndarray
        The input matrices for SVs.
    V: numpy.ndarray 
        Matrix of multigroup SVs 
    all_mus_over_d: list like 
    d : int
        The number of vectors to consider in the analysis (rank). 
    '''

    all_objs = [] 
    assert len(all_mus_over_d) == d 

    matrices_proj = copy.deepcopy(matrices) 

    for j in range(d): 

        Vi = V[:,j]

        s_vector = []
        for mat in matrices_proj: 
            s_vector.append(  np.linalg.svd(mat,compute_uv=False)[0]**2  )
        
        all_mus = all_mus_over_d[j] 

        assert len(matrices_proj) == len(all_mus) 

        # initialization 
        combination_matrix = all_mus[0] * ( matrices_proj[0].T @ matrices_proj[0] ) 
        for j in range(1, len(matrices_proj)): 
            combination_matrix += all_mus[j] * ( matrices_proj[j].T @ matrices_proj[j] )
        
        # Compute the eigenvalues using numpy's eig function
        eigenvalues, eigenvectors = np.linalg.eig(combination_matrix)

        # The largest eigenvalue
        largest_eigenvalue = np.max(eigenvalues)

        # objective 
        obj = np.dot(all_mus, s_vector) - largest_eigenvalue

        all_objs.append(obj) 

        # udpate projected matrices 
        for i in range(len(matrices_proj)):
            matrices_proj[i] = matrices_proj[i] - matrices_proj[i] @ np.outer(Vi, Vi)
        
    return all_objs 


def compute_z_objectives(V, matrices, d): 
    ''' compute maximum over groups of 
    squared singular value minus 
    projection onto fair singular vector norm 
    Compute dual objectives 
    Parameters:
    -----------
    V: numpy.ndarray 
        Matrix of multigroup SVs 
    matrices : numpy.ndarray
        The input matrices for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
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

    
if __name__ == '__main__': 
    
    data_string = sys.argv[1] 
    output_dir = sys.argv[2]         
    print(data_string) 
    
    N_rep = 10  # for each re´petition, we do a different partitioning and we store the results as well as the seed     
    matrices_pre =  fair_dataset_loader_duality(data_string)
    
    # preprocess 
    scaler = StandardScaler()  
    matrices = [] 
    for X in matrices_pre: 
         pre = np.asarray(X).astype(float) 
         pre_scaled = scaler.fit_transform(pre)
         matrices.append( pre_scaled ) 
    
    smallest_rank = min(  [np.linalg.matrix_rank(X) for X in matrices]  )

    if smallest_rank > 8: 
        d = 8 
    else: 
        d = smallest_rank - 1 
    
    for i in range(N_rep): 
                
        output_file_base = output_dir + "/" + data_string + "_" + str(i) 

        if data_string == "random5" or data_string=="random6": 
            # generate data here 
            matrices_pre =  fair_dataset_loader_duality(data_string)
            matrices = [] 
            for X in matrices_pre: 
                pre = np.asarray(X).astype(float) 
                pre_scaled = scaler.fit_transform(pre)
                matrices.append( pre_scaled ) 

            smallest_rank = min(  [np.linalg.matrix_rank(X) for X in matrices]  )

            if smallest_rank > 8: 
                d = 8 
            else: 
                d = smallest_rank - 1 

            output_file_base = output_dir + "/" + data_string + "_" + str(matrices[0].shape[1]) + "_" + str(i) 

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Shuffle the indices of the rows
        run_experiment_wrapper(matrices, d, output_file_base)


    
    