import gradio as gr
from retrieval import MODELS, search


def run(query, k):
    if not query.strip():
        raise gr.Error("Hãy nhập câu truy vấn.")
    return [[(path, f"#{rank} {image_id} ({score:.3f})")
             for rank, (image_id, path, score) in enumerate(search(query, name, int(k)), 1)]
            for name in MODELS]


with gr.Blocks(title="Tìm ảnh bằng văn bản") as demo:
    gr.Markdown("# Tìm ảnh bằng văn bản: OpenCLIP và SigLIP 2")
    query = gr.Textbox(label="Câu truy vấn", placeholder="a dog playing on the grass")
    k = gr.Slider(1, 10, value=5, step=1, label="Số ảnh hiển thị")
    button = gr.Button("Tìm ảnh", variant="primary")
    galleries = [gr.Gallery(label=name, columns=5, height="auto") for name in MODELS]
    button.click(run, [query, k], galleries)
    query.submit(run, [query, k], galleries)

demo.launch()
