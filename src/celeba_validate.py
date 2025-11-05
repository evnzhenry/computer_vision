import os
import json
import re


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def read_text(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception:
        return ''


def path_exists(rel_path):
    return os.path.exists(os.path.join(PROJECT_ROOT, rel_path))


def validate_files_and_content():
    checks = []

    def add_check(name, ok, details=None):
        checks.append({'name': name, 'ok': bool(ok), 'details': details})

    # 1) README is CelebA-only
    readme_p = os.path.join(PROJECT_ROOT, 'README.md')
    readme = read_text(readme_p)
    forbidden_terms = [
        'African', 'african_faces', 'Part A', 'Part B', 'VGGFace',
        'metrics_part_b', 'part_a_manifest', 'casia', 'CASIA', 'reports/Report.md'
    ]
    missing_terms = []
    if 'CelebA' not in readme:
        missing_terms.append('CelebA')
    forbidden_hits = [t for t in forbidden_terms if t in readme]
    add_check('README mentions CelebA', 'CelebA' in readme, {'missing': missing_terms})
    add_check('README has no non-CelebA references', len(forbidden_hits) == 0, {'hits': forbidden_hits})

    # 2) Presentation uses CelebA manifest and has no legacy loaders
    pres_p = os.path.join(PROJECT_ROOT, 'presentation', 'index.html')
    pres = read_text(pres_p)
    add_check('Slides load celeba_manifest.json', 'celeba_manifest.json' in pres)
    legacy_terms = ['metrics_part_b.json', 'part_a_manifest.json']
    legacy_hits = [t for t in legacy_terms if t in pres]
    add_check('Slides have no Part A/B loaders', len(legacy_hits) == 0, {'hits': legacy_hits})
    add_check('Slides link CelebA report', 'reports/CelebA_Report.md' in pres)

    # 3) Presentation assets present
    add_check('Assets: celeba_manifest.json exists', path_exists('presentation/assets/celeba_manifest.json'))
    add_check('Assets: celeba/ dir exists', path_exists('presentation/assets/celeba'))
    add_check('Assets: roadmap_gantt present', path_exists('presentation/assets/celeba/roadmap_gantt.png'))
    add_check('Assets: pipeline_next_steps present', path_exists('presentation/assets/celeba/pipeline_next_steps.png'))

    # 4) Reports present and clean
    add_check('Report: CelebA_Report.md exists', path_exists('reports/CelebA_Report.md'))
    add_check('Report: celeba_summary.json exists', path_exists('reports/celeba_summary.json'))
    add_check('Report: old Report.md absent', not path_exists('reports/Report.md'))

    # 5) Outputs contain key figures
    add_check('Figure: attr_prevalence_top12', path_exists('outputs/celeba_analysis/figures/attr_prevalence_top12.png'))
    add_check('Figure: attr_correlation', path_exists('outputs/celeba_analysis/figures/attr_correlation.png'))

    # 5b) Data sources exist
    add_check('Data: list_attr_celeba.csv exists', path_exists('data/archive/list_attr_celeba.csv'))
    add_check('Data: list_eval_partition.csv exists', path_exists('data/archive/list_eval_partition.csv'))
    add_check('Data: list_landmarks_align_celeba.csv exists', path_exists('data/archive/list_landmarks_align_celeba.csv'))
    add_check('Data: list_bbox_celeba.csv exists', path_exists('data/archive/list_bbox_celeba.csv'))
    add_check('Data: img_align_celeba folder exists', path_exists('data/archive/img_align_celeba'))

    # 6) Source tree does not include removed pipelines
    add_check('Source: part_a_features.py absent', not path_exists('src/part_a_features.py'))
    add_check('Source: part_b_classification.py absent', not path_exists('src/part_b_classification.py'))
    add_check('Source: main.py absent', not path_exists('src/main.py'))
    add_check('Source: auto_select_run_and_validate.py absent', not path_exists('src/auto_select_run_and_validate.py'))
    add_check('Source: prepare_presentation_assets.py absent', not path_exists('src/prepare_presentation_assets.py'))

    # 7) Global scan for forbidden terms in key files
    key_files = [
        'README.md',
        'presentation/index.html',
        'src/celeba_analysis.py',
        'reports/CelebA_Report.md'
    ]
    global_forbidden = ['african_faces', ' Part A', ' Part B', 'metrics_part_b', 'part_a_manifest', 'CASIA', 'casia', 'African Faces']
    hits = []
    for rel in key_files:
        text = read_text(os.path.join(PROJECT_ROOT, rel))
        for term in global_forbidden:
            if term in text:
                hits.append({'file': rel, 'term': term})
    add_check('Key files have no non-CelebA terms', len(hits) == 0, {'hits': hits})

    return checks


def summarize(checks):
    total = len(checks)
    passed = sum(1 for c in checks if c['ok'])
    return {'total_checks': total, 'passed': passed, 'failed': total - passed}


def main():
    checks = validate_files_and_content()
    summary = summarize(checks)
    out_dir = os.path.join(PROJECT_ROOT, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'celeba_validation.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'checks': checks}, f, indent=2)
    print(json.dumps({'summary': summary}, indent=2))


if __name__ == '__main__':
    main()