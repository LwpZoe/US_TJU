"""Aggregate five fold-validation results; never reads the independent test set."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS=['AUC','F1','MCC','DSC','ASD','HD','IoU','mAP','AP50','MRE','MAE','SDR@5px','SDR@10px']


def summarize(run_dirs, output_dir):
    if len(run_dirs)!=5:
        raise ValueError('Exactly five fold run directories are required')
    frames=[]
    for i,run in enumerate(run_dirs,1):
        path=Path(run)/'final_validation_metrics.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        frame=pd.read_csv(path)
        if frame['Task ID'].nunique()!=27:
            raise ValueError(f'Fold {i} has {frame["Task ID"].nunique()} tasks, expected 27')
        frame.insert(0,'fold',i)
        frames.append(frame)
    raw=pd.concat(frames,ignore_index=True)
    keys=['Task ID','Task Name']
    metric_cols=[c for c in METRICS if c in raw]
    result=raw.groupby(keys,dropna=False)[metric_cols].agg(['mean','std'])
    result.columns=[f'{metric}_{stat}' for metric,stat in result.columns]
    result=result.reset_index()
    group=raw.groupby(['fold','Task Name'],dropna=False)[metric_cols].mean(numeric_only=True)
    group=group.reset_index()
    group_summary=group.groupby('Task Name',dropna=False)[metric_cols].agg(['mean','std'])
    group_summary.columns=[f'{metric}_{stat}' for metric,stat in group_summary.columns]
    group_summary=group_summary.reset_index()
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(out/'five_fold_by_task_raw.csv',index=False)
    result.to_csv(out/'five_fold_by_task_mean_std.csv',index=False)
    group.to_csv(out/'five_fold_group_raw.csv',index=False)
    group_summary.to_csv(out/'five_fold_group_mean_std.csv',index=False)
    print(f'Five-fold summary saved to {out}')
    return result,group_summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',nargs=5,required=True)
    p.add_argument('--output-dir',required=True)
    a=p.parse_args()
    summarize(a.runs,a.output_dir)
