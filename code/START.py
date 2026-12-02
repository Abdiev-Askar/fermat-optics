from fermat_optics.api import available_cases, run_example

CASE = "mirror"
H = None
Q = None
PARAMETERS = {}
SHOW_PLOTS = True
SAVE_TO = None

if __name__ == "__main__":
    print("Cases:", ", ".join(available_cases()))
    result = run_example(
        CASE, h=H, q=Q, show=SHOW_PLOTS, output_directory=SAVE_TO, **PARAMETERS
    )
