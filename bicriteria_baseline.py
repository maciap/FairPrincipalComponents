import sys
import random 
from data_utils import makerealdata_full_rank_gaussian, makerealdata_full_rank_uniform
import numpy as np 
import os 
import preprocess_separately
import time 

def proj(X):
    return np.transpose(X)@np.linalg.pinv(X@np.transpose(X))@X

def frob_cost_of_proj(A, B):
    U, S, V = np.linalg.svd(B, full_matrices=False)
    rankB = np.linalg.matrix_rank(B)
    Ak = A@proj(V[0:rankB])
    #Atop = A - Ak
    #return np.linalg.norm(Atop)**2
    return Ak , V[0:rankB]

def topK(A, k):
    U, S, V = np.linalg.svd(A, full_matrices=False)
    return V[0:k]

def leverageIterate(A, w, p):
    wp = [wx**(1-2/p) for wx in w]
    M = np.linalg.pinv(np.transpose(A)@np.diag(wp)@A)
    weights = [np.transpose(ai)@M@ai for ai in A]
    wout = [wx**(p/2) for wx in weights]
    return wout

def lewisWeights(A, p):
    w = [1 for a in A]
    for i in range(100):
        w = leverageIterate(A, w, p)
    return w

def sampleRow(A, w):
    if np.sum(w) == 0:
        return A[np.random.choice(len(w))]
    probs = w / np.sum(w)
    return A[np.random.choice(len(w), p=probs)]

def lewisSample(A, p, numSamples):
    w = lewisWeights(A, p)
    outRows = []
    for i in range(numSamples):
        outRow = sampleRow(A,w)/numSamples
        outRows.append(outRow)
    return outRows

def bicriteria_method(A,B,d):

    birows = 30
    #Number of rows in G
    rows = birows
    #Number of cols in H
    cols = birows
    A = np.vstack((A, B))
    G = gaussian_matrix = np.random.normal(0, 1/rows, (rows, len(A)))
    H = gaussian_matrix = np.random.normal(0, 1/cols, (len(A[0]), cols))
    GAH = G@A@H

    #rank of bicriteria solution
    sol_rank = d
    #parameter for lewis weight sampling
    p = 1
    TGAH = lewisSample(GAH, p, sol_rank)
    #our algorithm solution
    bicrit_mat= TGAH@np.linalg.pinv(H)
    
    return bicrit_mat


def run_bicriteria(A,B,d, output_file): 

    f_out = open(output_file + "_bicriteria.txt", "w")
    f_out_time = open(output_file + "_time_bicriteria.txt", "w") 
    
    time_start = time.time() 
    Ua,sa,Vta=np.linalg.svd(A,full_matrices=False)
    Ub,sb,Vtb=np.linalg.svd(B,full_matrices=False)


    bicrit_mat  = bicriteria_method(A,B,d)

    P = bicrit_mat.copy() 

    U,s,Vt=np.linalg.svd(P,full_matrices=False)
    
    f_out_time.write(str(time.time() - time_start))
    f_out_time.close() 
    
    A_proj=A
    B_proj=B
    
    incremental_error_A = 0 
    incremental_error_B = 0 
    
    for i in range(1,d+1):
        
        Vd=Vt[:i,:].T
        
        Vi = Vt[(i-1):i,:].T 
        
        Ua_i,sa_i,Vta_i=np.linalg.svd(A_proj,full_matrices=False)
        Ub_i,sb_i,Vtb_i=np.linalg.svd(B_proj,full_matrices=False)
        
        Ad_i= sa_i[0]**2  #A_proj@Vta[0:1,:].T@Vta[0:1,:]
        Bd_i= sb_i[0]**2  #B_proj@Vtb[0:1,:].T@Vtb[0:1,:]
        
        print("Vi ", Vi.shape)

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


