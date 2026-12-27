"""Optional local MLflow experiment tracking."""
import argparse
from app import train,from_csv
def main():
    import mlflow
    p=argparse.ArgumentParser();p.add_argument('--csv');args=p.parse_args()
    _,metrics=train(from_csv(args.csv) if args.csv else None)
    mlflow.set_experiment('uplift-model-comparison')
    for learner,values in metrics.items():
        with mlflow.start_run(run_name=learner):
            mlflow.log_param('learner',learner);mlflow.log_param('dataset','local csv' if args.csv else 'synthetic')
            mlflow.log_metrics({k:v for k,v in values.items() if v is not None})
if __name__=='__main__':main()
