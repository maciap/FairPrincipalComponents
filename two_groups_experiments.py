from baseline_fairpca import run_sdp_fairpca
from baseline_bicriteria import run_bicriteria
from fairsvslib import run_multigroup_svd
import sys
from data_utils import fair_dataset_loader 
import numpy as np 
from sklearn.preprocessing import StandardScaler
import os 


def run_experiment(A,B,d, output_file_base):  
    '''
    Perform experiment and store results in files 
    Parameters:
    -----------
    A : numpy.ndarray
        The first input matrix for SVs.
    B : numpy.ndarray
        The second input matrix for SVs.
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file_base : str
        The base name for the output files where results will be saved with suitable extensions.

    '''
    
    run_multigroup_svd(A, B, d, output_file_base)
    #run_sdp_fairpca(A, B, d, output_file_base)    
    run_bicriteria(A, B, d, output_file_base)

if __name__ == '__main__': 
    
    data_string = sys.argv[1] 
    output_dir = sys.argv[2] 

    N_rep = 10  # Repetitions 
    A,B =  fair_dataset_loader(data_string)
    
    A = np.asarray(A).astype(float) 
    B = np.asarray(B).astype(float) 
    
    smallest_rank = min(np.linalg.matrix_rank(A), np.linalg.matrix_rank(B))
    
    d = 8 

    # preprocess 
    scaler = StandardScaler()    
    A = scaler.fit_transform(A)    
    B = scaler.fit_transform(B)    

    # run experiments 
    for i in range(N_rep): 
                
        output_file_base = output_dir + "/" + data_string + "_" + str(i) 
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        run_experiment(A, B, d, output_file_base)
    
    