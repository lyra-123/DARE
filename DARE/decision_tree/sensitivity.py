import os
import argparse
import numpy as np
import pandas as pd

def load_h5_dataset(h5_path):
    return pd.read_hdf(h5_path,'encoding_data').reset_index()

def reshape_f1_to_grid(data,n_qp,n_skip,n_re):
    data=data.groupby(['SEQ','QP','SKIP','RE'])['Accuracy'].mean().reset_index()
    data=data.sort_values(['SEQ','QP','SKIP','RE'])
    seq_ids=data['SEQ'].unique()
    f1_grid=data['Accuracy'].to_numpy().reshape(-1,n_qp,n_skip,n_re)
    return f1_grid,seq_ids

def calc_sensitivity_one(x):
    v_qp=np.var(np.mean(x,axis=(1,2)),ddof=0)
    v_skip=np.var(np.mean(x,axis=(0,2)),ddof=0)
    v_re=np.var(np.mean(x,axis=(0,1)),ddof=0)
    s_qp=2.0*np.sqrt(v_qp)
    s_skip=2.0*np.sqrt(v_skip)
    s_re=2.0*np.sqrt(v_re)
    return s_qp,s_skip,s_re

def calc_sensitivity(f1_grid,seq_ids):
    rows=[]
    for i in range(f1_grid.shape[0]):
        s_qp,s_skip,s_re=calc_sensitivity_one(f1_grid[i])
        rows.append({
            "seq":int(seq_ids[i]),
            "s_qp":float(s_qp),
            "s_skip":float(s_skip),
            "s_re":float(s_re)
        })
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--h5_path",type=str,required=True)
    parser.add_argument("--n_qp",type=int,default=5)
    parser.add_argument("--n_skip",type=int,default=5)
    parser.add_argument("--n_re",type=int,default=5)
    parser.add_argument("--out_csv",type=str,required=True)
    args=parser.parse_args()

    data=load_h5_dataset(args.h5_path)
    f1_grid,seq_ids=reshape_f1_to_grid(data,args.n_qp,args.n_skip,args.n_re)
    df=calc_sensitivity(f1_grid,seq_ids)

    out_dir=os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir,exist_ok=True)

    df.to_csv(args.out_csv,index=False)

if __name__=="__main__":
    main()
