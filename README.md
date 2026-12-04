# model-uncertainty-exploration

##Submitting Jobs
Job submission is handled by cluv[https://github.com/mila-iqia/cluv]. 
To submit a job from a personal computer,
log in to all clusters which support single-GPU jobs via `cluv login`, and
submit a named experiment using python -m slurm submit <experiment_name>. 

To check which commands will be run, use python -m slurm submit --dry-run <experiment_name>


Results from clusters can be fetched to the desktop with `cluv sync`.
It is possible to change the folder where experimental results end up by modifying
the SCRATCH folder in pyproject's tool.cluv.local.

