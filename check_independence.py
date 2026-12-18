"""Check that the GSE16134 samples kept as external validation are not re-profiled GSE10334 biopsies.
Writes <run_dir>/independence.json and <run_dir>/GSE16134_duplicate_check.csv
(one row per GSE16134 sample: removed as duplicate or kept, best-matching GSE10334 sample and r).   py -3.12 check_independence.py <run_dir>"""
import json, sys
import pandas as pd, numpy as np
D='F:/perio-omics-journal/data/'
a=pd.read_csv(D+'GSE10334_gene_expr.csv',index_col=0); pa=pd.read_csv(D+'GSE10334_pheno.csv',index_col=0)
b=pd.read_csv(D+'GSE16134_gene_expr.csv',index_col=0); pb=pd.read_csv(D+'GSE16134_pheno.csv',index_col=0)
g=a.index.intersection(b.index)
def z(X): X=X.loc[g].values; X=X-X.mean(1,keepdims=True); return (X-X.mean(0))/X.std(0)
A,B=z(a),z(b); R=B.T@A/len(g)
pat_a=pa.loc[a.columns,'patient'].values
# within GSE10334: best r to a sample from a DIFFERENT patient vs SAME patient
RA=A.T@A/len(g); np.fill_diagonal(RA,-1)
same=np.array([[pat_a[i]==pat_a[j] for j in range(len(pat_a))] for i in range(len(pat_a))])
diff_best=np.where(~same,RA,-1).max(1)
print('GSE10334 best r to other patient: median %.4f  max %.4f'%(np.median(diff_best),diff_best.max()))
best=R.max(1); dup=pb.loc[b.columns,'duplicate_of_GSE10334'].values
print('flagged dup best r: median %.4f min %.4f'%(np.median(best[dup]),best[dup].min()))
print('kept best r:        median %.4f max %.4f'%(np.median(best[~dup]),best[~dup].max()))
print('kept samples with best r above 99th pct of between-patient r:',(best[~dup]>np.percentile(diff_best,99)).sum(),'of',(~dup).sum())
# patient-consistency: do a GSE16134 patient's samples all match the same GSE10334 patient?
pb2=pb.loc[b.columns]; mp=pat_a[R.argmax(1)]
for lab,mask in [('flagged',dup),('kept',~dup)]:
    sub=pd.DataFrame({'p':pb2.patient.values[mask],'m':mp[mask]})
    multi=sub.groupby('p').filter(lambda x:len(x)>1).groupby('p').m.agg(lambda x:x.nunique()==1)
    print(lab,'patients with >1 sample whose samples all match one GSE10334 patient: %d/%d'%(multi.sum(),len(multi)))

pid=pb2.patient.values
out={"n_common_genes":int(len(g)),
 "gse10334_between_patient_best_r_median":float(np.median(diff_best)),"gse10334_between_patient_best_r_max":float(diff_best.max()),
 "removed_n":int(dup.sum()),"removed_best_r_median":float(np.median(best[dup])),
 "kept_n":int((~dup).sum()),"kept_patients":int(len(set(pid[~dup]))),"kept_best_r_median":float(np.median(best[~dup])),"kept_best_r_max":float(best[~dup].max())}
json.dump(out,open(sys.argv[1]+"/independence.json","w"),indent=1); print(out)
pd.DataFrame({"sample":b.columns,"patient":pid,"status":np.where(dup,"removed_duplicate","kept"),
              "best_match_GSE10334":a.columns[R.argmax(1)],"best_r":best.round(4)}
             ).to_csv(sys.argv[1]+"/GSE16134_duplicate_check.csv",index=False)
