from baseline_fairpca import run_sdp_fairpca, run_sdp_fairpca_multiple_groups, run_sdp_fairpca_multiple_groups_v2
from baseline_bicriteria import run_bicriteria_multiple_groups
from fairsvslib import * 
import sys
from data_utils import fair_dataset_loader_multiple_groups
import numpy as np 
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import os 

def run_experiment(matrices , d, output_file_base):  
    '''
    Perform experiment and store results in files 
    Parameters:
    -----------
    matrices : list of numpy.ndarray
        Input group matrices 
    d : int
        The number of vectors to consider in the analysis (rank). 
    output_file_base : str
        The base name for the output files where results will be saved with suitable extensions.

    '''

    run_frank_wolfe_multiple_groups(matrices, d, output_file_base)    
    #run_sdp_fairpca_multiple_groups(matrices, d, output_file_base) # this is the baseline of Samadi et al.   
    run_bicriteria_multiple_groups(matrices, d, output_file_base) # this is the baseline of Samadi et al. 
    

if __name__ == '__main__': 


    data_string = sys.argv[1] 
    output_dir = sys.argv[2]         
    print(data_string) 
    
    N_rep = 10
    matrices_pre =  fair_dataset_loader_multiple_groups(data_string)
    
    # preprocess matrices 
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

    # rune experiment 
    for i in range(N_rep): 
                
        output_file_base = output_dir + "/" + data_string + "_" + str(i) + "_new"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Shuffle the indices of the rows
        run_experiment(matrices, d, output_file_base)


    
    