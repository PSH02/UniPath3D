"""Local presentation for UniPath3D."""
import argparse
import inspect
import json
import sys
from functools import lru_cache
from pathlib import Path
from textwrap import dedent

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "3d_exp"
sys.path.insert(0, str(EXPERIMENTS))

from demo_final_1210 import KO, N, RULE, STUDENT, astar_order, mixed_heuristic, student_correction  # noqa: E402
from distill3d import train_distill  # noqa: E402
from eval_calib_1201 import apply_rule  # noqa: E402
from exp_coarse_face_1204 import face_coarse  # noqa: E402
from maps3d import bfs_dist  # noqa: E402
from maps3d_v3 import generate  # noqa: E402
from train3d_v3 import manhattan_field  # noqa: E402
from val_eval import load  # noqa: E402

ASTAR, WEIGHTED, COARSE = "A*", "가중 A* (1.5)", "거친 격자"
LITE, TINY, DS_LITE = "UniPath3D · Lite", "UniPath3D · Tiny", "UniPath3D · DS-Lite"
STUDENT_VIEW = "학생 모델"
WEIGHTS = {
    LITE: STUDENT,
    TINY: "ft3d_v5_kd_tiny_48k.pth",
    DS_LITE: "ft3d_v5_kd_ds_lite_broad_48k_s1.pth",
}
TRAINING_SOURCE = inspect.getsource(train_distill)
LOSS_START = TRAINING_SOURCE.index("        loss_gt =")
LOSS_END = TRAINING_SOURCE.index("        if a.w_log > 0:", LOSS_START)
LOSS_MIX = TRAINING_SOURCE.index("        loss = (1.0 - a.alpha)", LOSS_END)
UPDATE_START = TRAINING_SOURCE.index("        if not torch.isfinite(loss):")
UPDATE_END = TRAINING_SOURCE.index("        if ema_m is not None:", UPDATE_START)
SNIPPETS = {
    "탐색": inspect.getsource(mixed_heuristic) + "\n\n" + inspect.getsource(student_correction),
    "학습": (
        dedent(TRAINING_SOURCE[LOSS_START:LOSS_END]) + "\n# 증류 손실 계산\n"
        + TRAINING_SOURCE[LOSS_MIX:].splitlines()[0].strip()
        + "\n\n# 역전파와 가중치 갱신\n"
        + dedent(TRAINING_SOURCE[UPDATE_START:UPDATE_END])
    ),
}
CODE_NOTES = {
    "탐색": "거친 격자 보정에 학생 모델 보정의 0.25제곱을 곱합니다. 이 결합값으로 맨해튼 거리를 보정합니다.",
    "학습": "정답과 교사 예측을 비교해 손실을 계산하고 학생 가중치를 갱신합니다.",
}


def voxel_edges(blocked, origin, limit=3800):
    """Return joined voxel edges where the surface turns a corner."""
    segments = []
    for axis, coordinate_order in enumerate(((2, 0, 1), (0, 2, 1), (0, 1, 2))):
        cells = np.moveaxis(blocked, axis, -1)
        padded = np.pad(cells, ((1, 1), (1, 1), (0, 0)))
        a = padded[:-1, :-1]
        b = padded[:-1, 1:]
        c = padded[1:, :-1]
        d = padded[1:, 1:]
        edge = (a ^ b ^ c ^ d) | ((a == d) & (b == c) & (a != b))
        transitions = np.diff(np.pad(edge.astype(np.int8), ((0, 0), (0, 0), (1, 1))), axis=-1)
        start = np.argwhere(transitions == 1)
        end = np.argwhere(transitions == -1)
        segments.append(np.stack([start, end], axis=1)[..., coordinate_order])
    lines = np.concatenate(segments)
    if len(lines) > limit:
        lengths = np.abs(lines[:, 1] - lines[:, 0]).sum(axis=1)
        cutoff = np.partition(lengths, -limit)[-limit]
        long = lines[lengths > cutoff]
        lines = np.concatenate([long, sample(lines[lengths == cutoff], limit - len(long))])
    return lines.astype(np.float32) + origin - 0.5


def read_presets():
    rows = json.loads((ROOT / "docs/demo/demo.json").read_text(encoding="utf-8"))
    presets = {row["kind"]: (row["seed"], tuple(row["start"]), tuple(row["goal"])) for row in rows}
    presets["cave"] = (13200001, (11, 56, 46), (56, 50, 19))
    presets["terrain"] = (13400010, (47, 9, 47), (4, 27, 34))
    return presets


def solve(kind, preset, models):
    seed, start, goal = preset
    blocked, _ = generate(kind, N, seed=seed, split="test")
    manhattan = manhattan_field(goal, N)
    coarse, _ = face_coarse(blocked, goal)
    fields = {
        ASTAR: manhattan,
        WEIGHTED: 1.5 * manhattan,
        COARSE: apply_rule(RULE, manhattan, coarse),
    }
    for label, model in models.items():
        student = student_correction(model, blocked, goal)
        fields[label] = mixed_heuristic(manhattan, coarse, student)
    runs = {label: astar_order(blocked, start, goal, field) for label, field in fields.items()}
    points = np.concatenate([closed for closed, _, _ in runs.values()])
    low = np.maximum(points.min(axis=0) - 4, 0)
    high = np.minimum(points.max(axis=0) + 5, N)
    region = tuple(slice(lo, hi) for lo, hi in zip(low, high))
    return {
        "kind": kind, "seed": seed, "start": start, "goal": goal, "runs": runs,
        "optimal": int(bfs_dist(blocked, goal)[start]),
        "edges": voxel_edges(blocked[region], low), "bounds": (low, high),
    }


def point_trace(points, size, opacity=1, symbol="circle"):
    points = np.asarray(points).reshape(-1, 3)
    return go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
        marker={"color": "#111", "size": size, "opacity": opacity, "symbol": symbol}, hoverinfo="skip",
    )


def sample(points, limit):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=int)]


def plot_search(result, label, step):
    closed, path, cost = result["runs"][label]
    edges = np.full((len(result["edges"]), 3, 3), np.nan)
    edges[:, :2] = result["edges"]
    x, y, z = edges.reshape(-1, 3).T
    traces = [
        go.Scatter3d(x=x, y=y, z=z, mode="lines", line={"color": "#a6a6a6", "width": 1.15},
                     hoverinfo="skip"),
        point_trace(sample(closed[:step], 1900), 1.9, 0.29),
    ]
    if step >= len(closed) and cost >= 0:
        traces.append(go.Scatter3d(
            x=path[:, 0], y=path[:, 1], z=path[:, 2], mode="lines",
            line={"color": "#111", "width": 7}, hoverinfo="skip",
        ))
    traces.extend([
        point_trace([result["start"]], 6, symbol="circle-open"),
        point_trace([result["goal"]], 6, symbol="diamond"),
    ])
    low, high = result["bounds"]
    axes = {
        axis: {"range": [int(lo), int(hi)], "visible": False}
        for axis, lo, hi in zip(("xaxis", "yaxis", "zaxis"), low, high)
    }
    fig = go.Figure(traces)
    fig.update_layout(
        height=355, paper_bgcolor="white", showlegend=False,
        margin={"l": 0, "r": 0, "t": 0, "b": 0}, uirevision=result["seed"],
        scene={**axes, "bgcolor": "white", "aspectmode": "data",
               "camera": {"eye": {"x": 1.24, "y": -1.35, "z": 0.80}}},
    )
    return fig


def render_search(result, student, view, progress):
    view = student if view == STUDENT_VIEW else view
    names = (ASTAR, WEIGHTED, student)
    runs = result["runs"]
    budget = int(max(len(runs[name][0]) for name in (*names, view)) * progress / 100)
    baseline = len(runs[ASTAR][0])
    metrics = []
    for label in names:
        closed, _, cost = runs[label]
        shown = min(len(closed), budget)
        ratio = 100 * len(closed) / baseline
        status = f"비용 {cost:,} · A* 대비 {ratio:.1f}%" if budget >= len(closed) else "탐색 중"
        metrics.append(
            f'<div class="metric"><h3>{label}</h3><strong>{shown:,}</strong>'
            f'<span> 확장 노드</span><p>{status}</p></div>'
        )
    return '<div class="metric-strip">' + "".join(metrics) + "</div>", plot_search(result, view, budget)


def comparison_rows(result):
    baseline = len(result["runs"][ASTAR][0])
    optimal = result["optimal"]
    return [
        [name, f"{len(closed):,}", f"{100 * len(closed) / baseline:.1f}%",
         str(cost), f"+{100 * (cost / optimal - 1):.2f}%"]
        for name, (closed, _, cost) in result["runs"].items()
    ]


def problem_note(result):
    return (
        f"**{KO[result['kind']]}** · 시드 {result['seed']} · "
        f"출발 {result['start']} → 목표 {result['goal']} · 최단 비용 **{result['optimal']}**"
    )


def evaluation_rows():
    records = ROOT / "results"
    main_set = json.loads((records / "results_locked_1210.json").read_text(encoding="utf-8"))["main_set"]
    external = (
        ("Warframe 복셀 조각", "results_warframe_face_mix_1210.json"),
        ("3D 보로노이 방", "results_voronoi_1210.json"),
    )
    summaries = [(KO[kind], summary) for kind, summary in main_set.items()]
    for name, filename in external:
        record = json.loads((records / filename).read_text(encoding="utf-8"))
        summaries.append((name, record["summary"]))
    rows = []
    for name, summary in summaries:
        metrics = summary["methods"]["face_mix"]
        rows.append([name, f"{summary['n']:,}", f"{metrics['exp_mean']:.1%}",
                     f"+{metrics['cost_mean'] - 1:.2%}"])
    return rows


def create_demo(device):
    models = {label: load(EXPERIMENTS / filename, device) for label, filename in WEIGHTS.items()}
    presets = read_presets()

    @lru_cache(maxsize=len(presets))
    def run(kind):
        return solve(kind, presets[kind], models)

    initial = run("building")
    initial_metrics, initial_plot = render_search(initial, LITE, STUDENT_VIEW, 100)
    with gr.Blocks(title="UniPath3D · 3D 길찾기 시연", analytics_enabled=False, fill_width=True) as demo:
        result = gr.State(initial)
        gr.HTML(
            '<header class="project-title"><h1>UniPath3D</h1><span>3D 길찾기 시연</span></header>'
        )
        with gr.Tab("3D 시연"):
            with gr.Row(elem_classes="problem-controls"):
                with gr.Row(elem_classes="controls"):
                    kind = gr.Dropdown([(ko, key) for key, ko in KO.items()], value="building", label="맵")
                    student = gr.Dropdown(list(WEIGHTS), value=LITE, label="학생 모델")
                note = gr.Markdown(problem_note(initial), elem_classes="problem-note")
            metrics = gr.HTML(initial_metrics, elem_classes="metrics-wrap")
            with gr.Row(elem_classes="live-layout"):
                with gr.Column(elem_classes="map-panel"):
                    with gr.Row(elem_classes="plot-controls"):
                        view = gr.Radio(
                            [STUDENT_VIEW, ASTAR, WEIGHTED, COARSE], value=STUDENT_VIEW,
                            label="지도에 표시", elem_classes="view-control",
                        )
                        progress = gr.Slider(0, 100, value=100, step=1, label="탐색 진행 (%)")
                    plot = gr.Plot(initial_plot, show_label=False, container=False)
                    gr.Markdown("○ 출발　◆ 목표　· 확장 노드　━ 경로　|　드래그로 회전",
                                elem_classes="plot-legend")
                with gr.Column(elem_classes="code-panel"):
                    snippet = gr.Radio(list(SNIPPETS), value="탐색", label="시연 코드")
                    code_note = gr.Markdown(CODE_NOTES["탐색"])
                    preview = gr.Code(SNIPPETS["탐색"], language="python", interactive=False,
                                      lines=9, max_lines=17, wrap_lines=True, show_label=False,
                                      buttons=["copy"])

            def select_code(name):
                return CODE_NOTES[name], SNIPPETS[name]

            snippet.change(select_code, snippet, [code_note, preview], api_visibility="private")

        with gr.Tab("모델·평가"):
            gr.Markdown("### 선택한 문제의 결과")
            comparison_note = gr.Markdown(problem_note(initial))
            comparison = gr.Dataframe(
                value=comparison_rows(initial), headers=["방법", "확장 노드", "A* 대비", "경로 비용", "최단 대비"],
                interactive=False, show_label=False,
            )
            gr.Markdown("### 학생 모델 가중치")
            gr.Dataframe(
                value=[[label, f"{(EXPERIMENTS / filename).stat().st_size / 1024:.0f} KiB"]
                       for label, filename in WEIGHTS.items()],
                headers=["학생 모델", "파일 크기"], interactive=False, show_label=False,
            )
            gr.Markdown(
                "### 고정 평가 · Lite\n"
                "아래는 여러 문제의 기존 고정 평가 평균입니다. "
                "확장 노드 수에는 목표별 거친 격자 BFS와 모델 추론이 포함되지 않습니다."
            )
            gr.Dataframe(
                value=evaluation_rows(), headers=["평가 맵", "문제 수", "A* 대비 확장 노드", "최단 대비 비용 증가"],
                interactive=False, show_label=False,
            )

        with gr.Tab("탐색·학습 코드"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 탐색 코드\n거친 격자와 학생 모델을 결합한 휴리스틱을 계산합니다.")
                    gr.Code("\n".join(map(inspect.getsource, (face_coarse, mixed_heuristic, astar_order))),
                            language="python", interactive=False, label="공유 면 BFS와 휴리스틱", lines=21,
                            max_lines=26, buttons=["copy"])
                with gr.Column():
                    gr.Markdown("### 학습 코드\n교사 모델의 예측과 정답을 함께 써 학생 모델을 증류합니다.")
                    gr.Code(TRAINING_SOURCE, language="python", interactive=False,
                            label="distill3d.py · train_distill", lines=21, max_lines=26, buttons=["copy"])

        with gr.Tab("2분 발표 순서"):
            gr.Markdown((ROOT / "docs" / "presentation.md").read_text(encoding="utf-8"),
                        elem_classes="speaker-notes")

        def update(kind, student, view):
            current = run(kind)
            description = problem_note(current)
            return [current, 100, description, description, comparison_rows(current),
                    *render_search(current, student, view, 100)]

        kind.change(
            update, [kind, student, view], [result, progress, note, comparison_note, comparison, metrics, plot],
            api_name="compare", concurrency_id="map",
        )
        for event in (student.change, view.change, progress.release):
            event(render_search, [result, student, view, progress], [metrics, plot],
                  api_visibility="private", concurrency_id="map")
    return demo.queue(max_size=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("이 PyTorch 환경에서는 CUDA를 사용할 수 없습니다.")
    create_demo(args.device).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, footer_links=[],
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.neutral,
            font=["Malgun Gothic", "Apple SD Gothic Neo", "sans-serif"],
        ),
        css_paths=ROOT / "demo_assets" / "gradio.css",
    )


if __name__ == "__main__":
    main()
