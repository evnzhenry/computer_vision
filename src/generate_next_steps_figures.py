import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIG_DIR = os.path.join(PROJ, 'outputs', 'celeba_analysis', 'figures')
ASSETS_DIR = os.path.join(PROJ, 'presentation', 'assets', 'celeba')


def pipeline_diagram(path):
    plt.figure(figsize=(12, 3))
    ax = plt.gca(); ax.axis('off')
    boxes = [
        ('Data', 0.02), ('Preprocess', 0.18), ('Align', 0.34), ('Detect', 0.50), ('Embed', 0.66), ('Classify', 0.82)
    ]
    for label, x in boxes:
        ax.add_patch(Rectangle((x, 0.35), 0.12, 0.3, edgecolor='#4C78A8', facecolor='white', lw=2))
        ax.text(x+0.06, 0.5, label, ha='center', va='center', fontsize=12)
    for i in range(len(boxes)-1):
        x = boxes[i][1] + 0.12
        ax.add_patch(FancyArrow(x, 0.5, 0.04, 0, width=0.01, head_width=0.05, head_length=0.02, length_includes_head=True, color='#4C78A8'))
    ax.text(0.02, 0.1, 'Detectors: MTCNN/RetinaFace\nEmbeddings: ArcFace/FaceNet\nEvaluation: Accuracy, AUC, F1, Calibration', fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def roadmap_gantt(path):
    tasks = [
        ('Data QA', 0, 1),
        ('Alignment', 1, 2),
        ('Detector Eval', 2, 2),
        ('Embeddings', 3, 2),
        ('Classifier + Metrics', 4, 2),
        ('Bias Audit', 5, 1),
        ('Report & Slides', 6, 1)
    ]
    plt.figure(figsize=(10, 4))
    for i, (name, start, dur) in enumerate(tasks):
        plt.barh(i, dur, left=start, color='#72B7B2')
        plt.text(start + dur/2, i, name, ha='center', va='center', color='black')
    plt.yticks([])
    plt.xlabel('Weeks')
    plt.title('Project Roadmap (Indicative)')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    pipe_fig = os.path.join(FIG_DIR, 'pipeline_next_steps.png')
    road_fig = os.path.join(FIG_DIR, 'roadmap_gantt.png')
    pipeline_diagram(pipe_fig)
    roadmap_gantt(road_fig)
    # copy to assets
    for src in [pipe_fig, road_fig]:
        dst = os.path.join(ASSETS_DIR, os.path.basename(src))
        with open(src, 'rb') as fsrc, open(dst, 'wb') as fdst:
            fdst.write(fsrc.read())
    print('Generated next-step figures and copied to presentation assets.')


if __name__ == '__main__':
    main()