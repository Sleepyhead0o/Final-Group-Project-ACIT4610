# Final-Group-Project-ACIT4610

The ACIT4610 Final Group Project contains two problems, and they share the same Conda enviroment. 

- **Problem 1:** Bees Algorithm (BA) for Travelling Salesman Problem (TSP) and continuous optimization.
- **Problem 2:** Portfolio Optimization using Evolution Strategies (ES).


## Clone the Repository and Install the Environment

git clone git@github.com:Sleepyhead0o/Final-Group-Project-ACIT4610.git <br/>

cd Final-Group-Project-ACIT4610 <br/>

conda env create -f env.yml <br/>

conda activate acit4610-final-project <br/>

## Run Problem 1

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/tests.py                # checks distances, tours, functions and data files
python run_tsp.py                  # 120 TSP runs
python run_continuous.py           # 80 continuous runs
python make_tables_plots.py        # summary tables and figures

## Run Problem 2





