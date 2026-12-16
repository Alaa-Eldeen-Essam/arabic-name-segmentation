"""Web demo: paste names written without spaces, get them split by the character tagger (and the dictionary baseline).
Usage: python app.py <model.pt> <dataset.csv> [port]"""
import sys, time

import gradio as gr
import torch

from baseline import dictionary_baseline
from char_tagger import Tagger, segment
from data import load, split

model_path, csv = sys.argv[1], sys.argv[2]
port = int(sys.argv[3]) if len(sys.argv) > 3 else 7860
model = Tagger()
model.load_state_dict(torch.load(model_path))
model.eval()
base = dictionary_baseline(split(load(csv))[0]["train"]["target"])


def run(text):
    names = ["".join(c for c in n.lower() if c.isalpha()) for n in text.splitlines()]
    names = [n for n in names if n][:100]
    if not names:
        return [], ""
    t0 = time.perf_counter()
    out = segment(model, names)
    ms = (time.perf_counter() - t0) * 1000 / len(names)
    rows = [[n, o, b] for n, o, b in zip(names, out, (base(x) for x in names))]
    return rows, f"{len(names)} names · {ms:.2f} ms per name on CPU"


with gr.Blocks(title="Arabic Name Segmentation") as demo:
    gr.Markdown("# Arabic Name Segmentation\nNames written in Latin letters **without spaces** → split and capitalised "
                "by a small character model (runs on CPU).")
    inp = gr.Textbox(lines=6, label="One name per line", placeholder="mohamedalihassan")
    btn = gr.Button("Segment", variant="primary")
    table = gr.Dataframe(headers=["Input", "Model", "Dictionary baseline"], wrap=True)
    info = gr.Markdown()
    btn.click(run, inp, [table, info])

demo.launch(server_name="127.0.0.1", server_port=port)
