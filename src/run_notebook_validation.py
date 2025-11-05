import os
import json
from nbclient import NotebookClient
from nbformat import read, NO_CONVERT

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NB_PATH = os.path.join(PROJ, 'notebooks', 'celeba_analysis.ipynb')
FIG_DIR = os.path.join(PROJ, 'outputs', 'celeba_analysis', 'figures')


def execute_notebook(nb_path: str, timeout: int = 600) -> dict:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = read(f, as_version=NO_CONVERT)
    client = NotebookClient(nb, timeout=timeout, kernel_name='python3', allow_errors=False)
    client.execute()
    return { 'executed': True }


def check_outputs():
    expected = [
        'attr_prevalence_top12.png',
        'attr_correlation.png',
        'samples_smiling.png',
        'samples_male.png',
        'samples_young.png',
        'bbox_landmarks_samples.png',
    ]
    missing = [f for f in expected if not os.path.exists(os.path.join(FIG_DIR, f))]
    return {'expected': expected, 'missing': missing}


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    result = {'notebook_executed': False}
    try:
        execute_notebook(NB_PATH)
        result['notebook_executed'] = True
    except Exception as e:
        result['error'] = str(e)

    out_status = check_outputs()
    result.update(out_status)
    report_path = os.path.join(PROJ, 'reports', 'notebook_validation.json')
    os.makedirs(os.path.join(PROJ, 'reports'), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()